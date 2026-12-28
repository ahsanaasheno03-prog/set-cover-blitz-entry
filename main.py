import sys
sys.setrecursionlimit(10000)

def solve_one(U, masks):
    full = (1 << U) - 1
    # dedupe, drop empty
    masks = list({m for m in masks if m})
    union = 0
    for m in masks:
        union |= m
    if union != full:
        return -1
    if full == 0:
        return 0
    # drop dominated sets (subset of another)
    masks.sort(key=lambda m: -m.bit_count())
    kept = []
    for m in masks:
        dominated = False
        for k in kept:
            if m & ~k == 0:
                dominated = True
                break
        if not dominated:
            kept.append(m)
    masks = kept
    M = len(masks)
    # sets covering each element
    coverers = [[] for _ in range(U)]
    for i, m in enumerate(masks):
        mm = m
        while mm:
            b = mm & -mm
            coverers[b.bit_length() - 1].append(i)
            mm ^= b
    # neighbourhood of an element: union of sets containing it (packing bound)
    neigh = []
    for e in range(U):
        u = 0
        for i in coverers[e]:
            u |= masks[i]
        neigh.append(u)

    # greedy upper bound (a few deterministic variants)
    def greedy(weight_pow):
        uncovered = full
        cnt = 0
        while uncovered:
            best_i = -1
            best_s = -1.0
            for i, m in enumerate(masks):
                c = (m & uncovered).bit_count()
                if c:
                    s = c ** weight_pow
                    if s > best_s:
                        best_s = s
                        best_i = i
            if best_i < 0:
                return 10 ** 9
            uncovered &= ~masks[best_i]
            cnt += 1
        return cnt

    best = min(greedy(1.0), greedy(1.5), greedy(0.7))
    # trivial lower bound check
    max_size = max(m.bit_count() for m in masks)
    if (U + max_size - 1) // max_size >= best:
        return best

    seen = {}

    def search(uncovered, depth):
        nonlocal best
        # forced sets: element covered by exactly one useful set
        while uncovered:
            forced = -1
            mm = uncovered
            while mm:
                b = mm & -mm
                e = b.bit_length() - 1
                mm ^= b
                cnt = 0
                last = -1
                for i in coverers[e]:
                    if masks[i] & uncovered:
                        cnt += 1
                        last = i
                        if cnt > 1:
                            break
                if cnt == 0:
                    return
                if cnt == 1:
                    forced = last
                    break
            if forced < 0:
                break
            uncovered &= ~masks[forced]
            depth += 1
            if depth >= best:
                return
        if not uncovered:
            if depth < best:
                best = depth
            return
        prev = seen.get(uncovered)
        if prev is not None and prev <= depth:
            return
        seen[uncovered] = depth
        # lower bounds: packing + size
        rest = uncovered
        packing = 0
        while rest:
            b = rest & -rest
            e = b.bit_length() - 1
            packing += 1
            rest &= ~neigh[e]
        if depth + packing >= best:
            return
        uc = uncovered.bit_count()
        max_new = 0
        for m in masks:
            c = (m & uncovered).bit_count()
            if c > max_new:
                max_new = c
        if max_new and depth + (uc + max_new - 1) // max_new >= best:
            return
        # branch on uncovered element with fewest coverers
        branch_sets = None
        mm = uncovered
        while mm:
            b = mm & -mm
            e = b.bit_length() - 1
            mm ^= b
            opts = [i for i in coverers[e] if masks[i] & uncovered]
            if branch_sets is None or len(opts) < len(branch_sets):
                branch_sets = opts
                if len(opts) <= 2:
                    break
        branch_sets.sort(key=lambda i: -(masks[i] & uncovered).bit_count())
        for i in branch_sets:
            search(uncovered & ~masks[i], depth + 1)
            if depth + packing >= best:
                return

    search(full, 0)
    return best

def main():
    data = list(map(int, sys.stdin.buffer.read().split()))
    if not data:
        return
    it = iter(data)
    T = next(it)
    out = []
    for _ in range(T):
        try:
            U = next(it); M = next(it)
        except StopIteration:
            break
        masks = []
        for _ in range(M):
            try:
                k = next(it)
            except StopIteration:
                k = 0
            mask = 0
            for _ in range(k):
                try:
                    e = next(it)
                except StopIteration:
                    break
                if 0 <= e < U:
                    mask |= 1 << e
            masks.append(mask)
        out.append(str(solve_one(U, masks)))
    sys.stdout.write("\n".join(out) + ("\n" if out else ""))

if __name__ == "__main__":
    main()
