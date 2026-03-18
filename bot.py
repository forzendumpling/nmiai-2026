"""
NMiAI 2026 - Grocery Bot
Usage: python bot.py <url_or_token> [--debug]
Get a token by clicking "Play" on a map at app.ainm.no/challenge
"""
import asyncio
import websockets
import json
import sys
import heapq
from itertools import permutations

DEBUG = "--debug" in sys.argv


def log(*args):
    if DEBUG:
        print(*args)


# ---------------------------------------------------------------------------
# Pathfinding — A* with Manhattan heuristic
# ---------------------------------------------------------------------------

def astar(start, goal, impassable, grid_w, grid_h, blocked=None):
    """
    A* pathfinding. Explores far fewer nodes than BFS by biasing toward goal.
    Returns list of action strings, or None if unreachable.
    blocked: soft obstacles (other bots) — avoided but not impassable.
    """
    if start == goal:
        return []
    blocked = blocked or set()

    def h(x, y):
        return abs(x - goal[0]) + abs(y - goal[1])

    gx, gy = goal
    g_score = {start: 0}
    parent  = {start: (None, None)}   # pos -> (parent_pos, action)
    heap    = [(h(*start), 0, start)]
    dirs    = [(0, -1, "move_up"), (0, 1, "move_down"),
               (-1, 0, "move_left"), (1, 0, "move_right")]

    while heap:
        _, g, pos = heapq.heappop(heap)

        if g > g_score.get(pos, float("inf")):
            continue  # stale entry

        cx, cy = pos
        for dx, dy, action in dirs:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < grid_w and 0 <= ny < grid_h):
                continue
            if (nx, ny) in impassable or (nx, ny) in blocked:
                continue
            ng = g + 1
            if ng >= g_score.get((nx, ny), float("inf")):
                continue
            g_score[(nx, ny)] = ng
            parent[(nx, ny)] = (pos, action)
            if nx == gx and ny == gy:
                return _reconstruct(parent, (nx, ny))
            heapq.heappush(heap, (ng + h(nx, ny), ng, (nx, ny)))

    # Retry ignoring soft blocks (bot congestion)
    return astar_no_blocked(start, goal, impassable, grid_w, grid_h)


def astar_no_blocked(start, goal, impassable, grid_w, grid_h):
    """A* ignoring other bots — fallback when path is fully blocked."""
    if start == goal:
        return []

    def h(x, y):
        return abs(x - goal[0]) + abs(y - goal[1])

    gx, gy = goal
    g_score = {start: 0}
    parent  = {start: (None, None)}
    heap    = [(h(*start), 0, start)]
    dirs    = [(0, -1, "move_up"), (0, 1, "move_down"),
               (-1, 0, "move_left"), (1, 0, "move_right")]

    while heap:
        _, g, pos = heapq.heappop(heap)
        if g > g_score.get(pos, float("inf")):
            continue
        cx, cy = pos
        for dx, dy, action in dirs:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < grid_w and 0 <= ny < grid_h):
                continue
            if (nx, ny) in impassable:
                continue
            ng = g + 1
            if ng >= g_score.get((nx, ny), float("inf")):
                continue
            g_score[(nx, ny)] = ng
            parent[(nx, ny)] = (pos, action)
            if nx == gx and ny == gy:
                return _reconstruct(parent, (nx, ny))
            heapq.heappush(heap, (ng + h(nx, ny), ng, (nx, ny)))
    return None


def _reconstruct(parent, end):
    path = []
    cur  = end
    while parent[cur][0] is not None:
        path.append(parent[cur][1])
        cur = parent[cur][0]
    return path[::-1]


def path_len(start, goal, impassable, grid_w, grid_h):
    """Return actual shortest path length (A* distance). Used for TSP."""
    p = astar_no_blocked(start, goal, impassable, grid_w, grid_h)
    return len(p) if p is not None else 9999


def adjacent_walkable(pos, impassable, grid_w, grid_h):
    x, y = pos
    return [
        (x + dx, y + dy)
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]
        if 0 <= x + dx < grid_w and 0 <= y + dy < grid_h
        and (x + dx, y + dy) not in impassable
    ]


def nearest_adj(pos, item_pos, impassable, grid_w, grid_h):
    """Best walkable cell adjacent to item_pos, by Manhattan from pos."""
    adj = adjacent_walkable(item_pos, impassable, grid_w, grid_h)
    if not adj:
        return None
    return min(adj, key=lambda c: manhattan(pos, c))


def is_adjacent(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1


def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ---------------------------------------------------------------------------
# TSP — optimal pickup order for ≤3 items
# ---------------------------------------------------------------------------

def best_pickup_order(start, items, drop_zones, impassable, grid_w, grid_h):
    """
    Try every permutation of items and return the order that minimises
    total actual path length: start → item0 → item1 → ... → drop-off.
    Uses manhattan as a fast proxy; only computes real A* for tiebreaking.
    """
    if len(items) <= 1:
        return list(items)

    best_order, best_dist = None, float("inf")
    drop = min(drop_zones, key=lambda d: manhattan(start, d))

    for perm in permutations(items):
        dist = 0
        cur  = start
        for item in perm:
            item_pos = tuple(item["position"])
            adj = nearest_adj(cur, item_pos, impassable, grid_w, grid_h)
            if adj is None:
                dist = float("inf")
                break
            dist += manhattan(cur, adj)
            cur = item_pos   # after pickup, conceptually at shelf
        dist += manhattan(cur, drop)

        if dist < best_dist:
            best_dist  = dist
            best_order = list(perm)

    return best_order or list(items)


# ---------------------------------------------------------------------------
# Bot logic
# ---------------------------------------------------------------------------

class GroceryBot:

    def decide(self, state):
        grid   = state["grid"]
        grid_w = grid["width"]
        grid_h = grid["height"]

        walls       = set(tuple(w) for w in grid["walls"])
        shelf_cells = set(tuple(it["position"]) for it in state["items"])
        impassable  = walls | shelf_cells

        bots       = state["bots"]
        items      = state["items"]
        orders     = state["orders"]
        drop_zones = [tuple(d) for d in state.get("drop_off_zones", [state["drop_off"]])]

        active  = next((o for o in orders if o["status"] == "active"),  None)
        preview = next((o for o in orders if o["status"] == "preview"), None)

        remaining = self._remaining(active)

        # Items already in bot inventories that cover active order
        remaining_from_shelves = list(remaining)
        bot_will_deliver = {}
        for bot in bots:
            contrib = []
            tmp = list(remaining_from_shelves)
            for t in bot["inventory"]:
                if t in tmp:
                    tmp.remove(t)
                    contrib.append(t)
            remaining_from_shelves = tmp
            bot_will_deliver[bot["id"]] = contrib

        # Preview items not yet in inventories
        preview_from_shelves = list(self._remaining(preview)) if preview else []
        for bot in bots:
            for t in bot["inventory"]:
                if t in preview_from_shelves:
                    preview_from_shelves.remove(t)

        shelf_by_type = {}
        for it in items:
            shelf_by_type.setdefault(it["type"], []).append(it)

        bot_positions = {b["id"]: tuple(b["position"]) for b in bots}

        # --- Assign items to bots (active order first, then fill with preview) ---
        assigned_queues = {}   # bot_id -> [item, ...] in pickup order
        claimed_ids     = set()
        tmp_remaining   = list(remaining_from_shelves)
        tmp_preview     = list(preview_from_shelves)

        # All bots with free slots participate (sorted by proximity to needed items)
        all_bots_with_space = [b for b in bots if (3 - len(b["inventory"])) > 0]
        all_bots_with_space.sort(key=lambda b: self._dist_to_nearest(
            tuple(b["position"]), remaining_from_shelves or tmp_preview, shelf_by_type
        ))

        for bot in all_bots_with_space:
            bid       = bot["id"]
            pos       = tuple(bot["position"])
            free      = 3 - len(bot["inventory"])
            to_assign = []

            # Pass A: fill with active-order items
            for _ in range(free):
                if not tmp_remaining:
                    break
                ref = tuple(to_assign[-1]["position"]) if to_assign else pos
                best_item, best_dist = None, float("inf")
                for t in set(tmp_remaining):
                    for it in shelf_by_type.get(t, []):
                        if it["id"] not in claimed_ids:
                            d = manhattan(ref, tuple(it["position"]))
                            if d < best_dist:
                                best_dist, best_item = d, it
                if best_item:
                    claimed_ids.add(best_item["id"])
                    to_assign.append(best_item)
                    tmp_remaining.remove(best_item["type"])

            # Pass B: fill remaining slots with preview items (pre-picking)
            slots_left = free - len(to_assign)
            for _ in range(slots_left):
                if not tmp_preview:
                    break
                ref = tuple(to_assign[-1]["position"]) if to_assign else pos
                best_item, best_dist = None, float("inf")
                for t in set(tmp_preview):
                    for it in shelf_by_type.get(t, []):
                        if it["id"] not in claimed_ids:
                            d = manhattan(ref, tuple(it["position"]))
                            if d < best_dist:
                                best_dist, best_item = d, it
                if best_item:
                    claimed_ids.add(best_item["id"])
                    to_assign.append(best_item)
                    tmp_preview.remove(best_item["type"])

            if to_assign:
                # TSP: find optimal pickup order across all assigned items
                ordered = best_pickup_order(pos, to_assign, drop_zones, impassable, grid_w, grid_h)
                assigned_queues[bid] = ordered
                log(f"  Bot {bid}: route {[x['type'] for x in ordered]}")

        # --- Build actions ---
        actions = []
        for bot in bots:
            bid = bot["id"]
            pos = tuple(bot["position"])
            inv = bot["inventory"]
            other_bots = set(v for k, v in bot_positions.items() if k != bid)
            queue = assigned_queues.get(bid, [])

            action = self._action_for_bot(
                bid, pos, inv, bot_will_deliver[bid], queue,
                drop_zones, impassable, grid_w, grid_h, other_bots
            )
            log(f"  Bot {bid} @ {pos} inv={inv} → {action}")
            actions.append(action)

        return {"actions": actions}

    def _action_for_bot(self, bid, pos, inv, will_deliver, item_queue,
                        drop_zones, impassable, grid_w, grid_h, other_bots):

        # Deliver when: have active-order items AND (full OR nothing left to pick)
        should_deliver = bool(will_deliver) and (len(inv) >= 3 or not item_queue)

        if should_deliver:
            target_drop = min(drop_zones, key=lambda d: manhattan(pos, d))
            if pos == target_drop:
                return {"bot": bid, "action": "drop_off"}
            path = astar(pos, target_drop, impassable, grid_w, grid_h, other_bots)
            if path:
                return {"bot": bid, "action": path[0]}

        # Pick up next item (TSP-ordered)
        if item_queue:
            next_item = item_queue[0]   # already optimally ordered
            item_pos  = tuple(next_item["position"])

            if is_adjacent(pos, item_pos):
                return {"bot": bid, "action": "pick_up", "item_id": next_item["id"]}

            adj = adjacent_walkable(item_pos, impassable, grid_w, grid_h)
            if not adj:
                return {"bot": bid, "action": "wait"}

            # A* to the best adjacent cell
            target = min(adj, key=lambda c: manhattan(pos, c))
            if pos == target:
                return {"bot": bid, "action": "pick_up", "item_id": next_item["id"]}

            path = None
            for candidate in sorted(adj, key=lambda c: manhattan(pos, c)):
                path = astar(pos, candidate, impassable, grid_w, grid_h, other_bots)
                if path is not None:
                    break
            if path:
                return {"bot": bid, "action": path[0]}

        # Fallback: deliver any active-order items in inventory
        if will_deliver:
            target_drop = min(drop_zones, key=lambda d: manhattan(pos, d))
            if pos == target_drop:
                return {"bot": bid, "action": "drop_off"}
            path = astar(pos, target_drop, impassable, grid_w, grid_h, other_bots)
            if path:
                return {"bot": bid, "action": path[0]}

        return {"bot": bid, "action": "wait"}

    def _remaining(self, order):
        if not order:
            return []
        remaining = list(order["items_required"])
        for t in order["items_delivered"]:
            if t in remaining:
                remaining.remove(t)
        return remaining

    def _dist_to_nearest(self, pos, types, shelf_by_type):
        best = float("inf")
        for t in types:
            for it in shelf_by_type.get(t, []):
                best = min(best, manhattan(pos, tuple(it["position"])))
        return best


# ---------------------------------------------------------------------------
# WebSocket runner
# ---------------------------------------------------------------------------

async def play(token):
    if token.startswith("wss://") or token.startswith("ws://"):
        uri = token
    else:
        uri = f"wss://game.ainm.no/ws?token={token}"

    bot = GroceryBot()
    print("Connecting...")

    async with websockets.connect(uri) as ws:
        while True:
            msg  = await ws.recv()
            data = json.loads(msg)

            if data["type"] == "game_over":
                print(
                    f"\nGame over! "
                    f"Score: {data['score']} | "
                    f"Rounds: {data['rounds_used']} | "
                    f"Items: {data['items_delivered']} | "
                    f"Orders: {data['orders_completed']}"
                )
                break

            if data["type"] == "game_state":
                rnd = data["round"]
                if not DEBUG:
                    print(f"Round {rnd:>3}/{data['max_rounds']} | Score: {data['score']}", end="\r")
                else:
                    print(f"\n--- Round {rnd} | Score: {data['score']} ---")
                response = bot.decide(data)
                await ws.send(json.dumps(response))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("Usage: python bot.py <url_or_token> [--debug]")
        print("Get a token at app.ainm.no/challenge → click Play on a map")
        sys.exit(1)

    asyncio.run(play(args[0]))
