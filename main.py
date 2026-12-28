"""Exact minimum set cover, one answer per instance in a batch.

Method, per instance (sets and element sets are Python int bitmasks):

1. Reductions, repeated until none applies:
   - drop empty, duplicate and dominated sets (a set contained in
     another set is never needed for a smallest cover);
   - take essential sets (an element in only one set forces that set);
   - drop dominated elements (if every set covering e also covers f,
     covering e covers f, so f needs no separate attention).
2. Elements are renumbered by increasing degree (number of sets
   covering them), so the least significant uncovered bit is always
   an uncovered element with the fewest covering sets: the branching
   element.
3. A lower bound (largest-set sizes, and greedy packings of elements
   no two of which share a set) and a greedy upper bound. If they
   meet, that is the answer.
4. Otherwise iterative deepening on the decision problem "can the
   uncovered elements be covered by k more sets?", for k from the
   lower bound upward. The depth-first search branches on the
   branching element's covering sets and prunes with:
   - the size bound (the k largest set sizes must reach the number
     of uncovered elements; a branch set must cover enough new
     elements for the remaining k-1 sets to have any chance);
   - packing bounds in both element orders;
   - a memo of uncovered masks already shown uncoverable with a
     given k (kept across the deepening steps).
   The first k that succeeds, plus the essential sets taken, is the
   exact minimum; if no k below the greedy bound succeeds, the
   greedy bound is the minimum.
"""

import os
import sys

sys.setrecursionlimit(10000)


def solve_one(U, masks_in):
    full0 = (1 << U) - 1
    masks = list({m for m in masks_in if m})
    union = 0
    for m in masks:
        union |= m
    if union != full0:
        return -1
    if not full0:
        return 0

    # --- reductions -------------------------------------------------
    alive = full0          # elements still needing cover
    taken = 0              # essential sets taken so far
    while True:
        masks = list({m & alive for m in masks if m & alive})
        # Dominated sets: sorted by size, a set contained in an
        # already kept (at least as large) set is dropped.
        masks.sort(key=lambda m: -m.bit_count())
        kept = []
        for m in masks:
            for kk in kept:
                if m & ~kk == 0:
                    break
            else:
                kept.append(m)
        masks = kept
        # cov[e] = bitmask over set indices of the sets covering e.
        cov = [0] * U
        for i, m in enumerate(masks):
            mm = m
            while mm:
                b = mm & -mm
                cov[b.bit_length() - 1] |= 1 << i
                mm ^= b
        # Essential set: an alive element covered by exactly one set.
        ess = -1
        mm = alive
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            mm ^= b
            c = cov[e]
            if c and c & (c - 1) == 0:
                ess = c.bit_length() - 1
                break
        if ess >= 0:
            taken += 1
            alive &= ~masks[ess]
            if not alive:
                return taken
            continue
        # Dominated elements: f is dropped when some other alive e
        # has cov[e] contained in cov[f] (strictly, or equal with
        # e < f so one of two identical elements survives). Chains
        # of such implications end at a surviving element, so all
        # marked elements can go at once.
        elems = []
        mm = alive
        while mm:
            b = mm & -mm
            elems.append(b.bit_length() - 1)
            mm ^= b
        remove = 0
        for f in elems:
            cf = cov[f]
            for e in elems:
                if e != f:
                    ce = cov[e]
                    if ce | cf == cf and (ce != cf or e < f):
                        remove |= 1 << f
                        break
        if remove:
            alive &= ~remove
            if not alive:
                return taken
            continue
        break

    # --- renumber elements by increasing degree ---------------------
    masks = list({m & alive for m in masks if m & alive})
    deg = [0] * U
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            deg[b.bit_length() - 1] += 1
            mm ^= b
    elems = []
    mm = alive
    while mm:
        b = mm & -mm
        elems.append(b.bit_length() - 1)
        mm ^= b
    elems.sort(key=lambda e: deg[e])
    remap = {e: i for i, e in enumerate(elems)}
    n = len(elems)
    new_masks = []
    for m in masks:
        nm = 0
        mm = m
        while mm:
            b = mm & -mm
            nm |= 1 << remap[b.bit_length() - 1]
            mm ^= b
        new_masks.append(nm)
    masks = new_masks
    full = (1 << n) - 1

    # coverers[e]: masks of the sets covering e, largest first.
    # neigh[e]: union of those sets; a packing picks e, then no
    # element of neigh[e] can join the packing.
    coverers = [[] for _ in range(n)]
    neigh = [0] * n
    for m in masks:
        mm = m
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            coverers[e].append(m)
            neigh[e] |= m
            mm ^= b
    coverers = [tuple(sorted(c, key=lambda m: -m.bit_count()))
                for c in coverers]
    neigh = tuple(neigh)

    # pref[k] = total size of the k largest sets.
    # lbs[pc] = smallest k with pref[k] >= pc (size lower bound).
    sizes = sorted((m.bit_count() for m in masks), reverse=True)
    pref = [0]
    for s in sizes:
        pref.append(pref[-1] + s)
    lbs = [0] * (n + 1)
    kk = 0
    for pc in range(n + 1):
        while pref[kk] < pc:
            kk += 1
        lbs[pc] = kk

    # Lower bound: size bound and greedy packings in both orders.
    lb = lbs[n]
    for rev in (False, True):
        rest = full
        cnt = 0
        while rest:
            e = (rest.bit_length() - 1 if rev
                 else (rest & -rest).bit_length() - 1)
            cnt += 1
            rest &= ~neigh[e]
        if cnt > lb:
            lb = cnt

    # Greedy upper bounds (three deterministic tie/score variants).
    def greedy(pow_):
        uncovered = full
        cnt = 0
        while uncovered:
            best_s = -1.0
            best_m = 0
            for m in masks:
                c = (m & uncovered).bit_count()
                if c:
                    s = c ** pow_
                    if s > best_s:
                        best_s = s
                        best_m = m
            uncovered &= ~best_m
            cnt += 1
        return cnt

    ub = min(greedy(1.0), greedy(1.5), greedy(0.7))
    if lb >= ub:
        return taken + ub

    # --- decision search: cover `uncovered` with k more sets? -------
    # memo[uncovered] = largest k already shown impossible for it.
    # Every recursive call is pre-checked against memo by its parent,
    # so dfs itself does not re-check on entry.
    memo = {}

    def dfs(uncovered, k):
        if not uncovered:
            return True
        if k <= 0:
            return False
        pc = uncovered.bit_count()
        if lbs[pc] > k:
            memo[uncovered] = k
            return False
        # Packing bounds, low-degree elements first, then reverse.
        # Packed elements pairwise share no set, so each needs its
        # own set; if k are packed and elements remain outside their
        # neighbourhoods, at least k+1 sets are needed.
        rest = uncovered
        cnt = 0
        while rest:
            e = (rest & -rest).bit_length() - 1
            cnt += 1
            if cnt > k:
                memo[uncovered] = k
                return False
            rest &= ~neigh[e]
            if cnt == k and rest:
                memo[uncovered] = k
                return False
        rest = uncovered
        cnt = 0
        while rest:
            e = rest.bit_length() - 1
            cnt += 1
            if cnt > k:
                memo[uncovered] = k
                return False
            rest &= ~neigh[e]
            if cnt == k and rest:
                memo[uncovered] = k
                return False
        # Branch on the uncovered element with fewest covering sets
        # (the least significant bit, by the renumbering). A branch
        # set must cover at least `need` new elements, or the
        # remaining k-1 sets (largest sizes pref[k-1]) cannot reach
        # the rest.
        e = (uncovered & -uncovered).bit_length() - 1
        need = pc - pref[k - 1]
        if need <= 1:
            for m in coverers[e]:
                child = uncovered & ~m
                if memo.get(child, -1) < k - 1 and dfs(child, k - 1):
                    return True
        elif need == 2:
            for m in coverers[e]:
                inter = m & uncovered
                if inter & (inter - 1):  # covers >= 2 new elements
                    child = uncovered ^ inter
                    if memo.get(child, -1) < k - 1 and dfs(child, k - 1):
                        return True
        else:
            for m in coverers[e]:
                inter = m & uncovered
                if inter.bit_count() >= need:
                    child = uncovered ^ inter
                    if memo.get(child, -1) < k - 1 and dfs(child, k - 1):
                        return True
        memo[uncovered] = k
        return False

    for K in range(lb, ub):
        if dfs(full, K):
            return taken + K
    return taken + ub


def read_input():
    # Grader: the only file in the input directory is <id>.in and the
    # answer goes to <id>.out in the output directory. The directories
    # are /input and /output, unless MAKEFUN_INPUT_DIR /
    # MAKEFUN_OUTPUT_DIR name them (local grading). With no input
    # file, fall back to stdin/stdout.
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = [nm for nm in os.listdir(in_dir) if nm.endswith(".in")]
    except OSError:
        names = []
    if names:
        name = sorted(names)[0]
        with open(os.path.join(in_dir, name), "rb") as f:
            return f.read(), os.path.join(out_dir, name[:-3] + ".out")
    return sys.stdin.buffer.read(), None


def main():
    raw, out_path = read_input()
    data = list(map(int, raw.split()))
    if not data:
        return
    pos = 0
    T = data[pos]
    pos += 1
    out = []
    for _ in range(T):
        U = data[pos]
        M = data[pos + 1]
        pos += 2
        masks = []
        for _ in range(M):
            k = data[pos]
            pos += 1
            mask = 0
            for _ in range(k):
                mask |= 1 << data[pos]
                pos += 1
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    text = "\n".join(out) + ("\n" if out else "")
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()
