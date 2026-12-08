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
1. **Load Human Game Packs (`Dataset Packs...` / `Import SGFs...`):**
   - Click **`Dataset Packs...`** to download built-in human $19 \times 19$ game packs (OGS All-Ranks `25k–5d`, KGS Dan `4d–9d`, CWI Professional `1p–9p`), toggle already-downloaded packs **ON/OFF**, or click **`Only`** to study one pack exclusively.
   - Click **`Import SGFs...`** to index any local `.sgf`, folder, `.zip`, or `.tar.gz` archive into `~/.katrain/joseki_datasets/`.
2. **Place Stones & Highlight a Local Region:**
   - Place Black/White corner stones on the board (`Play`, `Black`, `White`, `Erase`).
   - Draw one or more highlight rectangles (`Box +`, `Box -`, or `Shift`-drag) defining the local region where unspecified intersections must be empty.
3. **Filter by Rank & Search:**
   - Pick a preset (`All`, `DDK`, `SDK`, `Dan`, `Pro`) or type any rank directly into `Min:` / `Max:` (e.g. `18k`, `4d`, `9p`).
   - Click **`Find Matches`** (or jump straight to **`2. Joseki Tree`**) to match across all **16 board symmetries** (8 rotations/reflections $\times$ 2 color swaps), automatically mapped into your chosen corner orientation and stone colors.

### Step 2 — `2. Joseki Tree`
- **Real-Game Context:** Every position is shown on a real human game board so ladders, pincers, and whole-board influence are always concrete.
- **Candidate Stones:**
  - **Top number:** How many unique games in the active pool keep cumulative line loss $\le \text{MaxLoss}$ (default `2.0` points) if that move is played.
  - **Bottom number & ring color:** Exact points lost (`0.0`, `-0.4`, ...) and viability in the **currently displayed game** (`Green` $\le 0.5\text{pt}$, `Lime` $\le 1.25\text{pt}$, `Amber` $\le \text{MaxLoss}$, `Red` $> \text{MaxLoss}$ in this game).
  - **Hover preview:** Hovering over any viable candidate previews KataGo's numbered continuation (`Hover:` default `10` moves, including extensions/tenukis outside the box) for the displayed game.
  - **Outside-box follow-ups (`Out>= 5`):** Follow-up moves that leave your initial highlight box are automatically included whenever they work in at least `Out>=` unique games.
  - **Configurable `BFS:` Precompute Depth (default `1`):** Once the foreground loading bar completes, Breadth-First Search precomputes viable continuations rooted at the line currently on screen (`0` skips precompute; `1` precomputes immediate next moves & replies; `2+` runs deeper layer-by-layer BFS in the background and streams results into your Save State).
- **Keyboard Navigation:**
  - **`Up` / `Down`:** Step through matching human games (with dynamic backfill from the full sorted pool as variations narrow).
  - **`Left`:** Unplace joseki stones; once at the start of the joseki, keep pressing `Left` to step backward through the human game moves *leading up to* the joseki.
  - **`Right`:** Step forward to the joseki start, re-place unplaced joseki stones, or cycle through multiple valid turns within the same game.
- **Handoff to Analysis Mode:** Click **`Analysis`** (or **`Open in Analysis`**) at any time to send the exact displayed game & joseki variation into KaTrain's main Analysis panel (`Play` preserves your active Play game untouched).

### Continuous Save States (`Saves...` / `~/.katrain/joseki_saves/*.jstate`)
- When you define a filter pattern and click **`Find Matches`** or **`2. Joseki Tree`** (or click **`Saves...`** on the `Sort By` bar), you can attach a **Save State** anchored to that pattern.
- Everything computed under that filter pattern—across all `Sort By` orders, rank tweaks, `MaxLoss<=` / `Out>=` changes, `1st: White/Black`, and deeper `BFS:` runs—is **batched and saved continuously** in a compact SQLite WAL `.jstate` file without slowing down KataGo or the UI.
- A Save State stores only what is expensive to recompute (KataGo evaluations and hover lines, typically well under 1 MB). Pattern matches are not stored: loading a Save State re-runs the ~3 second search in the background.
- **Save format note:** Save States written before save format 2 are invalidated. They show as unreadable in the `Saves...` list and must be re-explored.
- A Save State is **pinned to the game packs it was explored with**, so the same games (and their saved evaluations) come back even after you download more. Use **`Include New Packs...`** in the `Saves...` popup to widen it; new packs may mean recomputing for the same filters.
- **`Previous`** on the `Sort By` bar lists the sort orders and filters already used in the active Save State so you can switch back to ones that have saved data.

### Composable `Sort By >` Controls
Expand **`Sort By >`** to combine normalized probability-bell weights across:
- **Game Phase (`Open`, `Mid`, `End`):** Opening (`0%`), Middlegame (`50%`), or Endgame (`100%`) within each game.
- **Player Skill (`Skill` + `Wt`):** Peaks at your chosen ideal rank (defaults to `9p × 1`).
- **Points Lost (`Loss`):** Prioritizes `0.0pt`-loss lines (`>0`) or borderline lines (`<0`).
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
