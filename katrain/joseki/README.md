# Deep Joseki Teacher for KaTrain

**Deep Joseki Teacher** lets you study joseki and local shapes in the context of **real human $19 \times 19$ games** across every skill level (Double-Digit Kyu, Single-Digit Kyu, Amateur Dan, and Professional), powered by fast 16-way symmetry bitboard search and live KataGo variation evaluation.

---

## Quickstart

### 1. Prerequisites & Running
1. Install [uv](https://docs.astral.sh/uv/) and a GPU-enabled [KataGo](https://github.com/lightvector/KataGo) binary (e.g. `brew install katago` on macOS Apple Silicon).
2. Clone this repository and launch KaTrain:
   ```bash
   git clone https://github.com/arudich/katrain.git
   cd katrain
   uv sync
   uv run katrain
   ```
3. Click **`Joseki`** in the top-right mode switcher (`Play | Analysis | Joseki`) or choose **`Deep Joseki Teacher`** from the hamburger menu.

---

## Workflow

### Step 1 — `1. Pattern & Filter`
1. **Choose your games (`Setup` panel > `Import Games...`):**
   - **`Your Games`** tab: click **`Add Folder...`** to use a folder of your own SGF files. Every `.sgf` in it (and its subfolders) is discovered and read where it is; files are never copied or moved, and added, changed or deleted files are picked up on the next launch. The same list shows your downloaded packs below a separator, and each source can be switched **ON/OFF** or used exclusively with **`Only`**.
   - **`Download Packs`** tab: download built-in human $19 \times 19$ game packs (OGS All-Ranks `25k–5d`, KGS Dan `4d–9d`, CWI Professional `1p–9p`).
2. **Place Stones & Highlight a Local Region:**
   - Place Black/White corner stones on the board (`Play`, `Black`, `White`). The **Left / Right arrow keys undo and redo** stones and highlight boxes (the arrows above the board are clickable too); right-click removes a stone.
   - Draw one or more highlight rectangles (`Box +`, `Box -`, or `Shift`-drag) defining the local region where unspecified intersections must be empty.
3. **Filter by Rank & Search:**
   - Pick a preset (`All`, `DDK`, `SDK`, `Dan`, `Pro`) or type any rank directly into `Min:` / `Max:` (e.g. `18k`, `4d`, `9p`).
   - Click **`Find Matches`** (this also unlocks the **`2. Joseki Tree`** tab) to match across all **16 board symmetries** (8 rotations/reflections $\times$ 2 color swaps), automatically mapped into your chosen corner orientation and stone colors.

### Step 2 — `2. Joseki Tree`
- **Real-Game Context:** Every position is shown on a real human game board so ladders, pincers, and whole-board influence are always concrete.
- **Candidate Stones:**
  - **Top number:** How many unique games in the active pool keep cumulative line loss $\le \text{MaxLoss}$ (default `2.0` points) if that move is played.
  - **Bottom number & ring color:** Exact points lost (`0.0`, `-0.4`, ...) and viability in the **currently displayed game** (`Green` $\le 0.5\text{pt}$, `Lime` $\le 1.25\text{pt}$, `Amber` $\le \text{MaxLoss}$, `Red` $> \text{MaxLoss}$ in this game).
  - **Hover preview:** Hovering over any viable candidate previews KataGo's numbered continuation (`Hover:` default `12` moves, including extensions/tenukis outside the box) for the displayed game.
  - **Collapsible panels:** Click the `Sort By` or `Joseki Line Explorer` header to fold that panel away; the header then shows a one-line summary of its settings. The progress bars stay visible.
  - **Outside-box follow-ups (`Out>= 5`):** Follow-up moves that leave your initial highlight box are automatically included whenever they work in at least `Out>=` unique games.
  - **Configurable `BFS:` Precompute Depth (default `1`):** Once the foreground loading bar completes, Breadth-First Search precomputes viable continuations rooted at the line currently on screen (`0` skips precompute; `1` precomputes immediate next moves & replies; `2+` runs deeper layer-by-layer BFS in the background and streams results into your Save State).
- **Keyboard Navigation:**
  - **`Up` / `Down` (Select Game):** Step through matching human games (with dynamic backfill from the full sorted pool as variations narrow).
  - **`Left` / `Right` (Joseki Moves):** Take back or re-place the joseki moves you have played. These keys act on the joseki line only; they never walk through the game itself.
  - **`W` / `S` (Game Moves):** Step one turn forward (`W`) or back (`S`) through the game on screen, every turn.
  - **Timeline under the board:** a bar over every turn of the game on screen. Click or drag it to move through the game. As the engine checks them, turns where the current joseki line works are yellow, turns where it fails are dark red, and turns still being checked are grey; turns outside the stretch where the pattern fits are unmarked. On a turn where the line can be applied it is shown there with its candidate moves; elsewhere the plain game position is shown. The `?` icon beside the bar explains the colours on hover; the bar itself has no hover text.
  - **`A` / `D` (Viable Turns):** Jump to the previous / next turn of the game where the line works (the yellow parts of the timeline). Hold `W`, `S`, `A` or `D` to keep stepping: after a quarter of a second it repeats quickly, at the same pace for all four keys.
- **Handoff to Analysis Mode:** Click **`Analysis`** at any time to send the exact displayed game & joseki variation into KaTrain's main Analysis panel (`Play` preserves your active Play game untouched).

### Continuous Save States (`Saves...` / `~/.katrain/joseki_saves/*.jstate`)
- When you define a filter pattern and click **`Find Matches`** or **`2. Joseki Tree`** (or click **`Saves...`** on the `Sort By` bar), you can attach a **Save State** anchored to that pattern.
- Everything computed under that filter pattern—across all `Sort By` orders, rank tweaks, `MaxLoss<=` / `Out>=` changes, `1st: White/Black`, and deeper `BFS:` runs—is **batched and saved continuously** in a compact SQLite WAL `.jstate` file without slowing down KataGo or the UI.
- A Save State stores only what is expensive to recompute (KataGo evaluations and hover lines, typically well under 1 MB). Pattern matches are not stored: loading a Save State re-runs the ~3 second search in the background.
- **Save format note:** Save States written before save format 2 are invalidated. They show as unreadable in the `Saves...` list and must be re-explored.
- A Save State is **pinned to the game packs it was explored with**, so the same games (and their saved evaluations) come back even after you download more. Use **`Include New Packs...`** in the `Saves...` popup to widen it; new packs may mean recomputing for the same filters.
- The **`Saves...`** list shows each save's size on disk next to its pattern, evaluation count and last update.
- **`Previous`** on the `Sort By` bar lists the sort orders and filters already used in the active Save State so you can switch back to ones that have saved data.

### Composable `Sort By >` Controls
Expand **`Sort By >`** to combine normalized probability-bell weights across:
- **Game Phase (`Open`, `Mid`, `End`):** Opening (`0%`), Middlegame (`50%`), or Endgame (`100%`) within each game.
- **Player Skill (`Skill` + `Wt`):** Peaks at your chosen ideal rank (defaults to `9p × 1`).
- **Points lost is always applied:** the games on screen are listed by how little the best local move loses in each (ties keep the `Sort By` order), and the selected game stays selected as the list reorders.
- **Surrounding Thickness (`Thick: B / Even / W` + `Wt`):** Continuous 2D smooth-bubble outward ray-tracing around your highlighted region (capturing stone occlusion and gaps).

---

## Developer Notes

- **Quick-Reload Dev Preset:** Set `KATRAIN_JOSEKI_DEV_PRESET=1` when launching to pre-populate a test corner pattern (`B D17 + B C14` with L-shaped highlight `A15:E19 ∪ A13:D14`):
  ```bash
  KATRAIN_JOSEKI_DEV_PRESET=1 uv run katrain
  ```
- **Tests & Linting:**
  ```bash
  uv run ruff check
  CI=true uv run pytest tests -q
  ```
