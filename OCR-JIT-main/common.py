"""Shared pieces for the JIT student: prompt, data loading, CHURRO XML parsing, scoring."""
import json, os, re, unicodedata

try:
    import editdistance
except ImportError:  # pure-python fallback (no wheel for this interpreter)
    class editdistance:  # noqa: N801
        @staticmethod
        def eval(a, b):
            prev = list(range(len(b) + 1))
            for i, ca in enumerate(a, 1):
                cur = [i]
                for j, cb in enumerate(b, 1):
                    cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
                prev = cur
            return prev[-1]

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data', 'pilot12.jsonl')

#: the student's instruction. The same for every student model and every K, so
#: that zero-shot and compiled runs differ only in weights.
SYSTEM = ("You transcribe one region of a medieval Latin manuscript (a glossed legal codex). "
          "Write a diplomatic transcription: one output line per line of ink, abbreviations kept "
          "as written with their signs (ꝑ ꝓ ꝗ ꝯ ⁊ ꝛ ſ ı ꝺ and combining marks), nothing expanded, "
          "nothing normalised. Where you cannot read a span, write [...n...] with n the number "
          "of glyphs. If the region holds no writing, return an empty answer. Never supply text "
          "that is not in the ink.")
USER = "Transcribe this region."

#: CHURRO-3B's own template (churro_ocr presets), verbatim, with no user text.
CHURRO_SYSTEM = "Transcribe the entirety of this historical document to XML format."

#: min/max pixels for the Qwen2.5-VL processor: small marginal notes are
#: upscaled to at least ~200k px, a full text column (~900x2300) stays native.
MIN_PIXELS = 256 * 28 * 28
MAX_PIXELS = 3072 * 28 * 28


def load(leaves=None):
    recs = [json.loads(l) for l in open(DATA)]
    # unseen pages (build_new_pages.py), no H; JIT_CODEX=codex_masked.jsonl selects the masked crops
    codex = os.path.join(HERE, 'data', os.environ.get('JIT_CODEX', 'codex.jsonl'))
    if os.path.exists(codex):
        recs += [json.loads(l) for l in open(codex)]
    repo = os.environ.get('JIT_REPO')  # a checkout elsewhere than the cluster's ../repo
    for r in recs:
        if repo and '/repo/' in r['image']:
            r['image'] = os.path.join(repo, r['image'].split('/repo/', 1)[1])
    return [r for r in recs if leaves is None or r['leaf'] in leaves]


def churro_lines(xml):
    """<Line> elements of a CHURRO answer, with <Above> content inlined."""
    out = []
    for m in re.finditer(r'<Line[^>]*>(.*?)</Line>', xml, re.S):
        out.append(re.sub(r'<[^>]+>', '', m.group(1)).strip())
    return out


def norm(s):
    s = unicodedata.normalize('NFC', s or '')
    return '\n'.join(re.sub(r'[ \t]+', ' ', l).strip() for l in s.strip().split('\n') if l.strip())


#: tools/seat_score.py _SIGNS, verbatim: the repo's own fold for comparing
#: letter SHAPES across transcription conventions
_SIGNS = str.maketrans({'ꝑ': 'p', 'ꝓ': 'p', 'ꝕ': 'p', 'ꝗ': 'q', 'ꝙ': 'q', 'ꝛ': 'r',
                        'ꝝ': 'r', 'ꝵ': 'r', 'ꝺ': 'd', 'ꝼ': 'f', 'ſ': 's', 'ẜ': 's',
                        'ẝ': 's', 'ı': 'i', 'ȷ': 'j', 'ꝉ': 'l', 'ꝁ': 'k', 'ꝃ': 'k',
                        'ꝟ': 'v', 'ꝩ': 'v', 'ꜧ': 'h'})


def skel(t):
    """seat_score.skel: base letters only, marks/signs removed, u/v i/j folded."""
    t = re.sub(r'\{[^}]*\}', '', t or '')
    t = ''.join(ch for ch in unicodedata.normalize('NFD', t) if not unicodedata.combining(ch))
    t = t.translate(_SIGNS).lower().replace('v', 'u').replace('j', 'i')
    return re.sub(r'[^a-z]', '', t)


def skel_text(t):
    """Skeleton of every word, word and line breaks kept: a convention-free CER basis."""
    t = re.sub(r'\[\.\.\.[^\]]*\]', ' ', t or '')   # declared gaps carry no letters
    return '\n'.join(' '.join(w for w in (skel(x) for x in l.split()) if w)
                     for l in norm(t).split('\n'))


def cer(pred, ref):
    """Character error rate of pred against ref, whole region, line breaks count as one char."""
    p, r = norm(pred), norm(ref)
    if not r:
        return 0.0 if not p else 1.0
    return editdistance.eval(p, r) / len(r)


def repetition(text, n=20):
    """Largest fraction of the text covered by one repeated n-gram (loop detector)."""
    t = norm(text)
    if len(t) < 4 * n:
        return 0.0
    counts = {}
    for i in range(len(t) - n + 1):
        g = t[i:i + n]
        counts[g] = counts.get(g, 0) + 1
    top = max(counts.values())
    return min(1.0, top * n / len(t)) if top > 2 else 0.0
