"""Why does a system's block contiguity fall? Classify every block and every break:
  unread      block < 30% aligned (scores 0): is its text in the output at all (bag-of-characters recall)?
  stray       a short aligned run (< 10 chars) lying off the block's main forward chain (likely a repeated phrase
              matched to the wrong copy - an alignment artefact, not a reading error)
  insertion   the main chain jumps FORWARD in the output (other text sits inside the block); size = chars inserted
  backward    the main chain jumps backward (the block's text comes out of order)"""
import collections, json, os, statistics as st, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'dsl'))
import eval_ecpo as EV, churroir as G  # noqa: E402


def runs_of(b_idx, m):
    runs, cur = [], []
    for i in b_idx:
        if cur and not (1 <= m[i] - m[cur[-1]] <= (i - cur[-1]) + 3 + (i - cur[-1]) // 2):
            runs.append(cur); cur = []
        cur.append(i)
    if cur:
        runs.append(cur)
    return [r for r in runs if len(r) >= 4]


def chain(runs, m):
    """Longest chain of runs increasing in both gold and pred position, weighted by length."""
    best = []
    for k, r in enumerate(runs):
        cand = max((best[j] for j in range(k) if m[runs[j][-1]] < m[r[0]]), key=lambda c: c[0], default=(0, []))
        best.append((cand[0] + len(r), cand[1] + [k]))
    return set(max(best, key=lambda c: c[0])[1]) if best else set()


def analyse(rows):
    C = collections.Counter(); ins = []; unread_recall = []
    for fold, text in rows:
        gt = G.parse(open(os.path.join(EV.GT_DIR, fold + '.cir'), encoding='utf-8').read())
        blocks = [b for b in (EV.han(''.join(l.text for bl in z.blocks for l in bl.lines)) for s in gt.pages for z in s.zones) if len(b) >= 2]
        p = EV.han(text); m = EV.align(''.join(blocks), p); pc = collections.Counter(p); pos = 0
        for b in blocks:
            idx = [i for i in range(pos, pos + len(b)) if i in m]
            rs = runs_of(idx, m)
            if sum(map(len, rs)) / len(b) < 0.3:
                C['unread blocks (chars)'] += len(b)
                bc = collections.Counter(b); unread_recall.append(sum((bc & pc).values()) / len(b))
            else:
                C['read blocks (chars)'] += len(b)
                ch = chain(rs, m)
                main = [rs[k] for k in sorted(ch)]
                C['stray runs'] += len(rs) - len(main)
                for a, c in zip(main, main[1:]):
                    gap_g, gap_p = c[0] - a[-1], m[c[0]] - m[a[-1]]
                    if gap_p > gap_g + 3 + gap_g // 2:
                        C['insertion breaks'] += 1; ins.append(gap_p - gap_g)
                C['backward breaks'] += sum(1 for k in range(len(rs)) if k not in ch and len(rs[k]) >= 10)
            pos += len(b)
    tot = C['read blocks (chars)'] + C['unread blocks (chars)']
    print(f"  unread blocks: {C['unread blocks (chars)'] / tot:.2f} of chars; their characters found anywhere in output: "
          f"{st.mean(unread_recall) if unread_recall else 0:.2f}")
    print(f"  stray short runs (repeated phrases): {C['stray runs']}   long off-chain runs (true reorders): {C['backward breaks']}")
    print(f"  insertion breaks: {C['insertion breaks']}; inserted chars median {st.median(ins) if ins else 0:.0f}, "
          f"p25 {sorted(ins)[len(ins) // 4] if ins else 0}, p75 {sorted(ins)[3 * len(ins) // 4] if ins else 0}")


if __name__ == '__main__':
    claude = [(j['fold'], '\n'.join(c['answer'] for c in j['calls'] if c['step'] == 'read')) for j in map(json.loads, open('preds/ecpo/agent_test.jsonl'))]
    print('Claude agent'); analyse(claude)
    op = [(j['fold'], '\n'.join(z['text'] for z in j['zones'])) for j in map(json.loads, open('preds/ecpo/eng/e2_test.jsonl'))]
    print('Open (two-level + e2 + taught reader)'); analyse(op)
