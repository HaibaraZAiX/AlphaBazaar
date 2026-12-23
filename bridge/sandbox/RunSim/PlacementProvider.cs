using System.Diagnostics;
using BazaarGameShared.Domain.Core.Types;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;

namespace BazaarSandbox.RunSim;

/// <summary>Lays out a board for a fight: a start socket per piece of PlacementProblem.Pieces (-1: the
/// stash), or null to leave it to the rule.</summary>
public interface IPlacementProvider
{
    int[]? Place(PlacementProblem problem);
}

/// <summary>The calculator (PlacementSearch) on the output score.</summary>
public sealed class CalculatorPlacement : IPlacementProvider
{
    public PlacementOptions Options { get; init; } = new();

    public int[]? Place(PlacementProblem problem) => PlacementSearch.Run(problem, PlacementScore.Output(problem), Options).Starts;
}

/// <summary>
/// The placement model (tools/placement_model/serve.py) in a child process, or a shared model server on a
/// Unix-domain socket (command "unix:/path/to/sock", placement_s20/serve_socket.py), one lineup at a time per
/// client (callers on several threads take turns). Both speak the same protocol: a "ready" line first, then
/// one JSON request line and one JSON reply line per lineup. Without Pick its most likely layout; with Pick
/// the simulator picks among its candidates: by default the best output score over two seeds (16 short
/// fights for 8); with PickObjective "versus" the best real win rate against PickVs same-day boards of
/// PickPool, every candidate fighting the same boards on the same seeds.
/// </summary>
public sealed class ModelPlacement : IPlacementProvider, IDisposable
{
    private readonly Process? _process;
    private readonly string? _socketPath;
    private System.Net.Sockets.Socket? _socket;
    private TextReader _reader = TextReader.Null;
    private TextWriter _writer = TextWriter.Null;
    private readonly object _gate = new();
    public bool Pick { get; init; }
    /// <summary>"output" (default) or "versus" (needs PickPool and PickRepo).</summary>
    public string PickObjective { get; init; } = "output";
    public int PickVs { get; init; } = 8;
    public int PickSeeds { get; init; } = 1;
    public CardRepository? PickRepo { get; init; }
    public Dictionary<int, List<GhostPool.Board>>? PickPool { get; init; }

    /// <param name="command">A shell command that starts serve.py, or "unix:PATH" for a model server's socket.</param>
    public ModelPlacement(string command)
    {
        if (command.StartsWith("unix:"))
        {
            _socketPath = command["unix:".Length..];
            Connect();
            return;
        }
        _process = Process.Start(StartInfo(command))!;
        _reader = _process.StandardOutput;
        _writer = _process.StandardInput;
        var ready = _reader.ReadLine();
        if (ready is null || !ready.Contains("ready"))
            throw new InvalidOperationException($"the placement model did not start: {command}");
    }

    /// <summary>The command through /bin/sh; Windows has none, so there the words are split here and started directly.</summary>
    private static ProcessStartInfo StartInfo(string command)
    {
        if (!OperatingSystem.IsWindows())
            return new ProcessStartInfo("/bin/sh", new[] { "-c", command })
                { RedirectStandardInput = true, RedirectStandardOutput = true, UseShellExecute = false };
        var words = ShellWords(command);
        var utf8 = new System.Text.UTF8Encoding(false);
        var info = new ProcessStartInfo(words[0], words.Skip(1))
        {
            RedirectStandardInput = true, RedirectStandardOutput = true, UseShellExecute = false,
            StandardInputEncoding = utf8, StandardOutputEncoding = utf8,
        };
        info.Environment["PYTHONUTF8"] = "1";
        return info;
    }

    /// <summary>Splits what Python's shlex.quote joined: blanks separate words, '...' is literal, "..." may hold a quoted
    /// single quote. A backslash is an ordinary character (Windows paths).</summary>
    internal static List<string> ShellWords(string command)
    {
        var words = new List<string>();
        var word = new System.Text.StringBuilder();
        var (inWord, quote) = (false, '\0');
        foreach (var c in command)
        {
            if (quote != '\0')
            {
                if (c == quote) quote = '\0';
                else word.Append(c);
            }
            else if (c is '\'' or '"') (quote, inWord) = (c, true);
            else if (char.IsWhiteSpace(c))
            {
                if (inWord) words.Add(word.ToString());
                word.Clear();
                inWord = false;
            }
            else
            {
                word.Append(c);
                inWord = true;
            }
        }
        if (inWord) words.Add(word.ToString());
        return words.Count > 0 ? words : throw new ArgumentException("empty placement model command");
    }

    /// <summary>(Re)connects to the model server's socket and reads its ready line.</summary>
    private void Connect()
    {
        _socket?.Dispose();
        var socket = new System.Net.Sockets.Socket(System.Net.Sockets.AddressFamily.Unix, System.Net.Sockets.SocketType.Stream,
                                                   System.Net.Sockets.ProtocolType.Unspecified);
        socket.Connect(new System.Net.Sockets.UnixDomainSocketEndPoint(_socketPath!));
        var stream = new System.Net.Sockets.NetworkStream(socket, ownsSocket: false);
        _socket = socket;
        _reader = new StreamReader(stream, new System.Text.UTF8Encoding(false));
        _writer = new StreamWriter(stream, new System.Text.UTF8Encoding(false)) { AutoFlush = true, NewLine = "\n" };
        var ready = _reader.ReadLine();
        if (ready is null || !ready.Contains("ready"))
            throw new InvalidOperationException($"the placement model server did not answer: {_socketPath}");
    }

    /// <summary>A model placement from the command-line flags shared by env-server, play and place-run:
    /// --placement-model, --pick-objective output|versus, --pick-vs N (8), --pick-seeds K (1); the versus pick
    /// fights boards of pickPool (same day or the latest before).</summary>
    public static ModelPlacement FromArgs(string command, bool pick, Func<string, string?> arg, CardRepository repo, GhostPool? pickPool)
    {
        var objective = arg("--pick-objective") ?? "output";
        if (objective is not ("output" or "versus")) throw new ArgumentException($"--pick-objective {objective}: output or versus");
        if (objective == "versus" && pickPool is null) throw new ArgumentException("--pick-objective versus needs --ghosts");
        return new ModelPlacement(command)
        {
            Pick = pick, PickObjective = objective, PickRepo = repo,
            PickVs = int.TryParse(arg("--pick-vs"), out var vs) ? vs : 8,
            PickSeeds = int.TryParse(arg("--pick-seeds"), out var k) ? k : 1,
            PickPool = pickPool is not null ? pickPool.Boards.GroupBy(b => b.Day).ToDictionary(g => g.Key, g => g.ToList()) : null,
        };
    }

    /// <summary>The model's valid layouts for the problem, the most likely first.</summary>
    public List<int[]> Candidates(PlacementProblem problem)
    {
        var request = JsonConvert.SerializeObject(new
        {
            hero = problem.Hero, day = problem.Day, level = problem.Level, health = problem.HealthMax,
            low = problem.Low, high = problem.High,
            pieces = problem.Pieces.Select(p => new { id = p.Card, tier = p.Tier, ench = p.Enchantment, cells = p.Cells, gains = p.Gains, run = p.Run }),
            skills = problem.Skills.Select((s, i) => new { id = s.Card, tier = s.Tier, run = problem.SkillRun.ElementAtOrDefault(i) }),
            effects = problem.Effects.Select(e => new { id = e.Card, tier = e.Tier, socket = e.Socket }),
        });
        string? reply;
        lock (_gate)
        {
            reply = Ask(request);
            if (reply is null && _socketPath is not null)
            {
                // The server went away mid-run: one reconnect, then the rule takes over (null).
                try { Connect(); reply = Ask(request); }
                catch (Exception e) when (e is System.Net.Sockets.SocketException or IOException) { reply = null; }
            }
        }
        if (reply is null) return new();
        return ((JArray)JObject.Parse(reply)["candidates"]!).Select(c => ((JArray)c).Select(v => (int)v).ToArray())
            .Where(c => c.Length == problem.Pieces.Count && PlacementCheck.Valid(problem, c)).ToList();
    }

    private string? Ask(string request)
    {
        try
        {
            _writer.WriteLine(request);
            _writer.Flush();
            return _reader.ReadLine();
        }
        catch (IOException) { return null; }
        catch (System.Net.Sockets.SocketException) { return null; }
        catch (ObjectDisposedException) { return null; }
    }

    public int[]? Place(PlacementProblem problem) => Select(problem, Candidates(problem));

    /// <summary>The layout this placement picks among the candidates (the first, or the pick).</summary>
    public int[]? Select(PlacementProblem problem, List<int[]> candidates)
        => Pick && PickObjective == "versus" ? ChooseVersus(problem, candidates) : Choose(problem, candidates, Pick);

    /// <summary>The picked layout, then the other candidates in the model's order (play tries them in turn
    /// when one cannot be laid out, e.g. its stash would overflow).</summary>
    public List<int[]> Ranked(PlacementProblem problem, bool forceVersus = false)
    {
        var candidates = Candidates(problem);
        int[]? first;
        if (forceVersus)
        {
            if (PickPool is null || PickPool.Count == 0 || PickRepo is null)
                throw new InvalidOperationException("UseVersusPicker=true requires non-empty ModelPlacement.PickPool and PickRepo");
            first = ChooseVersus(problem, candidates);
        }
        else
        {
            first = Select(problem, candidates);
        }
        if (first is null) return new();
        return candidates.Where(c => !ReferenceEquals(c, first)).Prepend(first).ToList();
    }

    /// <summary>The first candidate, or with pick the one the simulator scores best on seeds 1 and 2.</summary>
    public static int[]? Choose(PlacementProblem problem, List<int[]> candidates, bool pick)
    {
        if (candidates.Count == 0) return null;
        if (!pick) return candidates[0];
        var output = PlacementScore.Output(problem);
        return candidates.MaxBy(c => output(c, 1) + output(c, 2));
    }

    /// <summary>The candidate with the most wins against PickVs boards of the problem's day (or the latest day
    /// before it) drawn on a seed of the day and the lineup, PickSeeds fights each on the same seeds for every
    /// candidate; ties go to the model's order. Candidates alike up to swapping pieces of one kind fight once.</summary>
    public int[]? ChooseVersus(PlacementProblem problem, List<int[]> candidates)
    {
        if (candidates.Count <= 1 || PickPool is null || PickPool.Count == 0 || PickRepo is null) return candidates.FirstOrDefault();
        var day = PickPool.Keys.Where(d => d <= problem.Day).DefaultIfEmpty(PickPool.Keys.Min()).Max();
        var lineup = string.Join(",", problem.Pieces.Select(p => p.Kind).OrderBy(k => k, StringComparer.Ordinal));
        var rng = new Random(problem.Day * 1_000_003 + StableHash(lineup));
        var opponents = PickPool[day].OrderBy(_ => rng.Next()).Take(PickVs).ToList();
        var wins = new Dictionary<string, int>();
        int Wins(int[] starts)
        {
            var key = problem.Key(starts);
            if (wins.TryGetValue(key, out var hit)) return hit;
            var won = 0;
            for (var o = 0; o < opponents.Count; o++)
                for (var s = 0; s < PickSeeds; s++)
                    if (PlacementScore.Fight(problem, starts, GhostPool.Build(PickRepo, opponents[o], ECombatantId.Opponent, "ghost"), 80_000 + o * 101 + s).Won)
                        won++;
            return wins[key] = won;
        }
        var best = candidates[0];
        var bestWins = Wins(best);
        foreach (var c in candidates.Skip(1))
            if (Wins(c) is var w && w > bestWins) (best, bestWins) = (c, w);
        return best;
    }

    /// <summary>FNV-1a, the same in every process (string.GetHashCode is not).</summary>
    internal static int StableHash(string text)
    {
        uint hash = 2166136261;
        foreach (var c in text) { hash ^= c; hash *= 16777619; }
        return (int)(hash & 0x7fffffff);
    }

    public void Dispose()
    {
        if (_socket is not null)
        {
            _socket.Dispose();
            return;
        }
        try
        {
            _process!.StandardInput.Close();
            if (!_process.WaitForExit(5000)) _process.Kill();
        }
        catch (InvalidOperationException)
        {
        }
    }
}

/// <summary>
/// The fight-by-fight comparison: before each PvP of a run, the board as it is about to fight
/// (Current) and the calculator's, the model's and the model-with-the-simulator's layouts of the same
/// cards, each fought against the same --vs same-day boards (--seeds fights each). One JSON line per
/// PvP; the run itself plays on with its own layout.
/// </summary>
public sealed class PlacementAudit
{
    private readonly CardRepository _repo;
    private readonly Dictionary<int, List<GhostPool.Board>> _byDay;
    private readonly ModelPlacement _model;
    private readonly int _vs, _seeds;
    private readonly TextWriter _out;
    private readonly object _gate = new();
    private readonly CalculatorPlacement _calculator = new();

    public PlacementAudit(CardRepository repo, GhostPool opponents, ModelPlacement model, int vs, int seeds, TextWriter output)
    {
        (_repo, _model, _vs, _seeds, _out) = (repo, model, vs, seeds, output);
        _byDay = opponents.Boards.GroupBy(b => b.Day).ToDictionary(g => g.Key, g => g.ToList());
    }

    /// <param name="run">The run's seed: with the day it fixes which boards measure (the same for every method).</param>
    public Action<RunSimulator, PlacementProblem, bool> Probe(int run) => (_, problem, pvp) =>
    {
        if (!pvp || problem.Current is null || problem.Pieces.Count == 0) return;
        var day = _byDay.Keys.Where(d => d <= problem.Day).DefaultIfEmpty(_byDay.Keys.Min()).Max();
        var rng = new Random(run * 1009 + problem.Day);
        var opponents = _byDay[day].OrderBy(_ => rng.Next()).Take(_vs).ToList();
        double Win(int[] starts) => opponents.SelectMany((o, i) => Enumerable.Range(0, _seeds).Select(s =>
            PlacementScore.Fight(problem, starts, GhostPool.Build(_repo, o, ECombatantId.Opponent, "ghost"), 70_000 + i * 101 + s).Won ? 1.0 : 0))
            .DefaultIfEmpty(0).Average();
        var clock = Stopwatch.StartNew();
        var calculator = _calculator.Place(problem) ?? problem.Current;
        var calculatorMs = clock.Elapsed.TotalMilliseconds;
        clock.Restart();
        var candidates = _model.Candidates(problem);
        var model = ModelPlacement.Choose(problem, candidates, false) ?? problem.Current;
        var modelMs = clock.Elapsed.TotalMilliseconds;
        clock.Restart();
        var pick = ModelPlacement.Choose(problem, candidates, true) ?? problem.Current;
        var pickMs = modelMs + clock.Elapsed.TotalMilliseconds;
        var line = JsonConvert.SerializeObject(new
        {
            run, day = problem.Day, pieces = problem.Pieces.Count, fielded = problem.Current.Count(s => s >= 0),
            rule = Win(problem.Current), calculator = Win(calculator), model = Win(model), pick = Win(pick),
            calculator_ms = Math.Round(calculatorMs), model_ms = Math.Round(modelMs), pick_ms = Math.Round(pickMs),
        });
        lock (_gate) _out.WriteLine(line);
    };
}

public sealed partial class RunSimulator
{
    /// <summary>Lays out the board before each fight in place of Rebalance + Arrange (place-run,
    /// env-server --placement-provider). The layout holds for later strength checks until the board
    /// changes, like the policy's (PolicyPlacement). An answer that is not a valid layout leaves the
    /// fight to the rule.</summary>
    public IPlacementProvider? PlacementProvider { get; set; }

    /// <summary>Called before each fight once the board is laid out: the fight's problem (Current is the
    /// layout about to fight) and whether it is the PvP (PlacementAudit).</summary>
    public Action<RunSimulator, PlacementProblem, bool>? FightProbe { get; set; }

    internal static int ProviderFallbacks;
    /// <summary>Optional card GUID pinned onto board (starts[k] >= 0) in PlaceByProvider while _day < PinUntilDay.</summary>
    public Guid? PinCardOnBoard { get; set; }
    public int PinUntilDay { get; set; }
    /// <summary>When true, PlaceByProvider reranks ModelPlacement candidates via ChooseVersus (toggled post-prefix via opcode 5).</summary>
    public bool UseVersusPicker { get; set; }

    /// <summary>Process-wide and per-run placement pin, versus-pick, and provider fallback counters.</summary>
    internal static int PinBeamHit, PinForcedSwap, PinUnsatisfied, VersusPickCalls;
    public int SlotPinBeamHit { get; private set; }
    public int SlotPinForcedSwap { get; private set; }
    public int SlotPinUnsatisfied { get; private set; }
    public int SlotProviderFallbacks { get; private set; }
    public int SlotVersusPickCalls { get; private set; }

    private int[]? BuildPinnedLayout(
        PlacementProblem problem,
        List<Held> heldItems,
        int othersCells,
        List<int> pinIdxs,
        int[]? baseStarts)
    {
        var unlockedWidth = problem.High - problem.Low + 1;
        // Pick highest-tier (then largest-cell, then earliest) copy of the pinned card that fits unlocked width.
        var kPin = pinIdxs
            .Where(k => heldItems[k].Cells <= unlockedWidth)
            .OrderByDescending(k => Array.IndexOf(RunData.TierOrder, heldItems[k].Tier))
            .ThenByDescending(k => heldItems[k].Cells)
            .ThenBy(k => k)
            .DefaultIfEmpty(-1)
            .First();
        if (kPin < 0) return null;

        var starts = Enumerable.Repeat(-1, heldItems.Count).ToArray();
        var cursor = problem.Low;
        starts[kPin] = cursor;
        cursor += heldItems[kPin].Cells;

        // Pack remaining items previously boarded in baseStarts first (highest tier, largest cells, leftmost),
        // then stash items (largest cells, highest tier) so freed board cells from a displaced large item can absorb stash items.
        IEnumerable<int> otherCandidates = baseStarts is not null && baseStarts.Length == heldItems.Count
            ? Enumerable.Range(0, heldItems.Count)
                .Where(k => k != kPin && baseStarts[k] >= 0)
                .OrderByDescending(k => Array.IndexOf(RunData.TierOrder, heldItems[k].Tier))
                .ThenByDescending(k => heldItems[k].Cells)
                .ThenBy(k => baseStarts[k])
                .Concat(
                    Enumerable.Range(0, heldItems.Count)
                        .Where(k => k != kPin && baseStarts[k] < 0)
                        .OrderByDescending(k => heldItems[k].Cells)
                        .ThenByDescending(k => Array.IndexOf(RunData.TierOrder, heldItems[k].Tier))
                        .ThenBy(k => k))
            : Enumerable.Range(0, heldItems.Count)
                .Where(k => k != kPin)
                .OrderByDescending(k => Array.IndexOf(RunData.TierOrder, heldItems[k].Tier))
                .ThenByDescending(k => heldItems[k].Cells)
                .ThenBy(k => k);

        foreach (var k in otherCandidates)
        {
            if (cursor + heldItems[k].Cells <= problem.High + 1)
            {
                starts[k] = cursor;
                cursor += heldItems[k].Cells;
            }
        }
        if (!PlacementCheck.Valid(problem, starts)) return null;
        var benched = othersCells + heldItems.Where((_, k) => starts[k] < 0).Sum(h => h.Cells);
        return benched <= StashCells ? starts : null;
    }

    private void PlaceByProvider(bool allowRebalanceFallback = true)
    {
        var problem = PlacementProblem();
        var heldItems = _board.Concat(_stash).Where(h => _repo.Items.ContainsKey(h.Card.Id)).ToList();
        var othersCells = _board.Concat(_stash).Where(h => !_repo.Items.ContainsKey(h.Card.Id)).Sum(h => h.Cells);
        var pinIdxs = (PinCardOnBoard is { } pinId && _day < PinUntilDay)
            ? Enumerable.Range(0, heldItems.Count).Where(k => heldItems[k].Card.Id == pinId).ToList()
            : null;
        var pinActive = pinIdxs is { Count: > 0 };

        int[]? starts = null;
        if (PlacementProvider is ModelPlacement mp)
        {
            if (UseVersusPicker)
            {
                Interlocked.Increment(ref VersusPickCalls);
                SlotVersusPickCalls++;
            }
            var validRanked = new List<int[]>();
            foreach (var cand in mp.Ranked(problem, forceVersus: UseVersusPicker))
            {
                if (cand.Length != problem.Pieces.Count || !PlacementCheck.Valid(problem, cand)) continue;
                var benched = othersCells + heldItems.Where((_, k) => cand[k] < 0).Sum(h => h.Cells);
                if (benched <= StashCells) validRanked.Add(cand);
            }
            if (!pinActive)
            {
                if (validRanked.Count > 0) starts = validRanked[0];
            }
            else
            {
                var hit = validRanked.FirstOrDefault(c => pinIdxs!.Any(k => c[k] >= 0));
                if (hit is not null)
                {
                    starts = hit;
                    Interlocked.Increment(ref PinBeamHit);
                    SlotPinBeamHit++;
                }
                else
                {
                    var baseStarts = validRanked.Count > 0 ? validRanked[0] : problem.Current;
                    var forced = BuildPinnedLayout(problem, heldItems, othersCells, pinIdxs!, baseStarts);
                    if (forced is not null)
                    {
                        starts = forced;
                        Interlocked.Increment(ref PinForcedSwap);
                        SlotPinForcedSwap++;
                    }
                    else
                    {
                        starts = validRanked.Count > 0 ? validRanked[0] : null;
                        Interlocked.Increment(ref PinUnsatisfied);
                        SlotPinUnsatisfied++;
                    }
                }
            }
        }
        else
        {
            starts = PlacementProvider!.Place(problem);
            // Person.Place() (PlayServer) may call PlayReconcile() and reorder _board/_stash; refresh problem before Valid.
            problem = PlacementProblem();
            heldItems = _board.Concat(_stash).Where(h => _repo.Items.ContainsKey(h.Card.Id)).ToList();
            othersCells = _board.Concat(_stash).Where(h => !_repo.Items.ContainsKey(h.Card.Id)).Sum(h => h.Cells);
            if (pinActive && starts is not null && starts.Length == problem.Pieces.Count && PlacementCheck.Valid(problem, starts))
            {
                pinIdxs = Enumerable.Range(0, heldItems.Count).Where(k => heldItems[k].Card.Id == PinCardOnBoard!.Value).ToList();
                if (pinIdxs.Any(k => starts[k] >= 0))
                {
                    Interlocked.Increment(ref PinBeamHit);
                    SlotPinBeamHit++;
                }
                else
                {
                    var forced = BuildPinnedLayout(problem, heldItems, othersCells, pinIdxs, starts);
                    if (forced is not null)
                    {
                        starts = forced;
                        Interlocked.Increment(ref PinForcedSwap);
                        SlotPinForcedSwap++;
                    }
                    else
                    {
                        Interlocked.Increment(ref PinUnsatisfied);
                        SlotPinUnsatisfied++;
                    }
                }
            }
        }
        if (starts is null || starts.Length != problem.Pieces.Count || !PlacementCheck.Valid(problem, starts))
        {
            Interlocked.Increment(ref ProviderFallbacks);
            SlotProviderFallbacks++;
            if (allowRebalanceFallback)
            {
                _placed = null;
                Rebalance();
            }
            return;
        }
        // The same pieces in the same order as PlacementProblem() lists them.
        var held = heldItems;
        var others = _board.Concat(_stash).Where(h => !_repo.Items.ContainsKey(h.Card.Id)).ToList();
        var placed = held.Select((h, k) => (Held: h, Socket: starts[k])).Where(p => p.Socket >= 0).OrderBy(p => p.Socket).ToList();
        _board.Clear();
        _board.AddRange(placed.Select(p => p.Held));
        // What is left waits in the stash; past its cells it is sold, as in Rebalance.
        // When CommitActive, commit-locked item is ordered first in stash so it never overflows to auto-sell.
        _stash.Clear();
        var stashCells = 0;
        var stashCandidates = CommitActive
            ? others.Concat(held.Where((_, k) => starts[k] < 0)).OrderByDescending(IsCommitLocked)
            : others.Concat(held.Where((_, k) => starts[k] < 0));
        foreach (var h in stashCandidates)
        {
            if (stashCells + h.Cells <= StashCells)
            {
                _stash.Add(h);
                stashCells += h.Cells;
            }
            else
            {
                if (IsCommitLocked(h))
                    throw new InvalidOperationException(
                        $"PlaceByProvider overflow cannot auto-sell commit-locked item {h.Card.Name} (uid={h.Uid}, day={_day}, until={CommitUntilDay})");
                AddGold(SellValue(h));
                Note("sold", $"{h.Card.Name}@{h.Tier}");
                Interlocked.Increment(ref RebalanceSales);
            }
        }
        _placed = placed;
    }
}

/// <summary>
/// Whole runs of the sparring bot with a placement of choice, and the fight-by-fight comparison.
///
///   place-run --ghosts PATH [--hero Vanessa] [--runs 64] [--seed 1] [--split train|eval]
///             [--placement rule|calculator|model|model-pick] [--model-command "python serve.py ..."]
///             [--audit audit.jsonl] [--audit-vs 16] [--audit-seeds 1] --out runs.jsonl
///
/// --split picks the PvP opponents (eval: recorded on or after --eval-from; without it, all of them);
/// the bot's prior and the audit's opponents are always the train boards. With --audit, every PvP's
/// board is also laid out by the calculator, the model and the model with the simulator's pick, and
/// all four are fought against the same same-day boards (PlacementAudit).
/// </summary>
public static class PlacementRunCommand
{
    public static int Execute(CardRepository repo, string dbPath, string[] args)
    {
        string? Arg(string key)
        {
            var index = Array.IndexOf(args, key);
            return index >= 0 && index + 1 < args.Length ? args[index + 1] : null;
        }
        int Int(string key, int fallback) => int.TryParse(Arg(key), out var v) ? v : fallback;
        var evalFrom = Arg("--eval-from");
        var config = new RunConfig { Hero = Arg("--hero") ?? "Vanessa" };
        var tierFile = Arg("--encounter-tiers") ?? RunConfig.DefaultEncounters;
        if (File.Exists(tierFile)) config.EncounterTiersByDay = JObject.Parse(File.ReadAllText(tierFile));
        var data = RunData.Load(dbPath);
        var all = GhostPool.Load(Arg("--ghosts")!);
        var train = all.Where(b => GhostPool.Trains(b, evalFrom));
        var opponents = Arg("--split") == "eval" ? all.Where(b => GhostPool.Evals(b, evalFrom)) : train;
        var prior = new Prior(train, config.Hero);
        var placement = Arg("--placement") ?? "rule";
        using var model = placement.StartsWith("model") || args.Contains("--audit")
            ? ModelPlacement.FromArgs(Arg("--model-command")!, placement == "model-pick", Arg, repo, train) : null;
        IPlacementProvider? provider = placement switch
        {
            "calculator" => new CalculatorPlacement(),
            "model" or "model-pick" => model,
            _ => null,
        };
        using var auditFile = Arg("--audit") is { } auditPath ? new StreamWriter(auditPath) { AutoFlush = true } : null;
        var audit = auditFile is null ? null : new PlacementAudit(repo, train, model!, Int("--audit-vs", 16), Int("--audit-seeds", 1), auditFile);

        var (runs, baseSeed) = (Int("--runs", 64), Int("--seed", 1));
        var rows = new List<(int Wins, int Losses, int Days)>();
        var started = DateTime.UtcNow;
        using var writer = new StreamWriter(Arg("--out") ?? "place_runs.jsonl");
        for (var r = 0; r < runs; r++)
        {
            var seed = baseSeed + r;
            var sim = new RunSimulator(data, repo, opponents, prior, config, seed)
                { PlacementProvider = provider, FightProbe = audit?.Probe(seed) };
            var result = sim.Run(seed);
            var (wins, losses, days) = ((int)result["wins"]!, (int)result["losses"]!, (int)result["lastDay"]!);
            rows.Add((wins, losses, days));
            writer.WriteLine(JsonConvert.SerializeObject(new { seed, placement, wins, losses, last_day = days, outcome = (string?)result["outcome"] }));
        }
        var mean = rows.Average(x => x.Wins);
        var se = Math.Sqrt(rows.Sum(x => (x.Wins - mean) * (x.Wins - mean)) / Math.Max(1, rows.Count - 1) / rows.Count);
        Console.WriteLine($"{runs} runs, placement {placement}: wins {mean:F3} ± {se:F3} (se), PvP win rate "
                          + $"{rows.Sum(x => x.Wins) / (double)Math.Max(1, rows.Sum(x => x.Wins + x.Losses)):F3}, last day {rows.Average(x => x.Days):F2}, "
                          + $"{(DateTime.UtcNow - started).TotalMinutes:F1} min");
        return 0;
    }
}
