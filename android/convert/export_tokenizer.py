"""CosyVoice 3's tokenizer (Qwen2 byte-level BPE + special tokens) -> tokenizer.bin, and test cases for the Kotlin port.

    export_tokenizer.py HF_DIR OUT_DIR TEST_RESOURCES_DIR

Little endian: "BPE1", int32 number of merges, int32[256] token of each byte, then the merges sorted by pair:
int64 (left << 32 | right), int32 rank, int32 merged token; int32 number of special tokens, each int32 id, int32 length, UTF-8."""
import ast, json, os, struct, sys

import numpy as np
from transformers import AutoTokenizer
from transformers.convert_slow_tokenizer import bytes_to_unicode

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')
CASES = ['Здравствуйте! Сегодня прекрасная погода.', 'You are a helpful assistant.<|endofprompt|>Привет', "I'm sure we'll do it, don't you?", 'Ёжик — ёлка… «цитата»',
         'Привет,\nмир!\n\n  Два  пробела ', '收到好友从远方寄来的生日礼物。', 'こんにちは、世界', '안녕하세요', 'Straße über Köln', "L'été, ça va?", '¿Qué tal? ¡Bien!', '12345 рублей 50%',
         'Ха-ха [laughter] смешно[breath], <strong>очень</strong>!', 'Й й ё', 'emoji 😀 тест', 'iPhone и Wi-Fi', "it'S THE'RE", ' ', 'а', 'Съешь же ещё этих мягких французских булок, да выпей чаю.', '[ià][zh]', 'a\r\nb', "'S'll"]


def load(hf):
    tree = ast.parse(open(f'{ROOT}/cosyvoice/tokenizer/tokenizer.py').read())
    c = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'CosyVoice3Tokenizer')
    special = next(ast.literal_eval(n.value) for n in ast.walk(c) if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == 'special_tokens')
    t = AutoTokenizer.from_pretrained(f'{hf}/CosyVoice-BlankEN')
    t.add_special_tokens(special)
    return t


def main():
    hf, out, tests = sys.argv[1:]
    t = load(hf)
    vocab = json.load(open(f'{hf}/CosyVoice-BlankEN/vocab.json'))
    merges = [m.split(' ') for m in open(f'{hf}/CosyVoice-BlankEN/merges.txt').read().split('\n') if m and not m.startswith('#version')]
    key = np.array([vocab[a] << 32 | vocab[b] for a, b in merges], np.int64)
    order = np.argsort(key)
    b2u = bytes_to_unicode()
    special = sorted((i, s.content) for i, s in t.added_tokens_decoder.items())
    with open(f'{out}/tokenizer.bin', 'wb') as f:
        f.write(b'BPE1' + struct.pack('<i', len(merges)) + np.array([vocab[b2u[i]] for i in range(256)], '<i4').tobytes())
        f.write(key[order].astype('<i8').tobytes() + order.astype('<i4').tobytes())
        f.write(np.array([vocab[a + b] for a, b in merges], '<i4')[order].tobytes() + struct.pack('<i', len(special)))
        for i, s in special:
            f.write(struct.pack('<2i', i, len(s.encode())) + s.encode())
    os.makedirs(tests, exist_ok=True)
    json.dump([[c, t.encode(c)] for c in CASES], open(f'{tests}/tokenizer.json', 'w'), ensure_ascii=False, indent=0)
    print(len(merges), 'merges,', len(special), 'special tokens, first', special[:4], 'last', special[-1])


if __name__ == '__main__':
    main()
