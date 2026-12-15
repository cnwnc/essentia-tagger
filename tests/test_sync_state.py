import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import sync  # noqa: E402


def set_mtime(path, ts):
    os.utime(path, (ts, ts))


class PendingByAlbumTest(unittest.TestCase):
    def test_fresh_terminal_sidecar_skips_unchanged_source(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            music = root / 'music'
            tree = root / 'tree'
            audio = music / 'Artist' / 'Album' / '01.opus'
            audio.parent.mkdir(parents=True)
            audio.write_bytes(b'audio')
            sidecar = tree / 'Artist' / 'Album' / '01.error'
            sidecar.parent.mkdir(parents=True)
            sidecar.write_text('{"terminal":true}')

            base = 1_000_000_000
            set_mtime(audio, base)
            set_mtime(sidecar, base + 10)
            self.assertEqual(sync.pending_by_album(music, tree), {})

            set_mtime(audio, base + 20)
            albums = sync.pending_by_album(music, tree)
            self.assertEqual(
                albums,
                {'Artist/Album': [(audio, 'Artist/Album/01.opus')]})


class StoreBatchTest(unittest.TestCase):
    def test_successful_storage_clears_prior_error_marker(self):
        with tempfile.TemporaryDirectory() as td:
            tree = Path(td)
            rel = 'Artist/Album/01.json'
            out_json = tree / rel
            out_json.parent.mkdir(parents=True)
            out_json.write_text('old')
            sidecar = out_json.with_suffix('.error')
            sidecar.write_text('{"terminal":true}')

            data = b'{"schema":1,"path":"Artist/Album/01.opus"}'
            sync.store_batch(tree, [(rel, data)], [])

            self.assertEqual(out_json.read_bytes(), data)
            self.assertFalse(sidecar.exists())

    def test_terminal_error_gets_sidecar_and_nonterminal_stays_pending(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tree = root / 'tree'
            music = root / 'music'
            tree.mkdir()
            errors = [
                {'path': 'Artist/Album/01.opus', 'error': 'decode failed',
                 'terminal': True},
                {'path': 'Artist/Album/02.flac', 'error': 'inference failed',
                 'terminal': False},
            ]
            sync.store_batch(tree, [], errors)

            sidecar = tree / 'Artist' / 'Album' / '01.error'
            self.assertTrue(sidecar.exists())
            self.assertEqual(json.loads(sidecar.read_text())['error'],
                             'decode failed')
            self.assertFalse(
                (tree / 'Artist' / 'Album' / '02.error').exists())
            lines = [json.loads(line) for line in
                     (tree / '.errors.jsonl').read_text().splitlines()]
            self.assertEqual([line['path'] for line in lines],
                             ['Artist/Album/01.opus', 'Artist/Album/02.flac'])

            base = 1_000_000_000
            for name in ('01.opus', '02.flac'):
                audio = music / 'Artist' / 'Album' / name
                audio.parent.mkdir(parents=True, exist_ok=True)
                audio.write_bytes(b'audio')
                set_mtime(audio, base)
            set_mtime(sidecar, base + 10)
            albums = sync.pending_by_album(music, tree)
            self.assertEqual(
                albums,
                {'Artist/Album': [
                    (music / 'Artist' / 'Album' / '02.flac',
                     'Artist/Album/02.flac')]})


if __name__ == '__main__':
    unittest.main()
