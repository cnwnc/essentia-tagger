import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import core  # noqa: E402
import schema  # noqa: E402


def fake_essentia(mono_loader):
    essentia = types.ModuleType('essentia')
    essentia.__path__ = []
    standard = types.ModuleType('essentia.standard')
    standard.MonoLoader = mono_loader
    essentia.standard = standard
    return {'essentia': essentia, 'essentia.standard': standard}


def ffmpeg_result(samples):
    return types.SimpleNamespace(
        returncode=0,
        stdout=np.asarray(samples, dtype=np.float32).tobytes(),
        stderr=b'')


class DecodeAudioTest(unittest.TestCase):
    def test_opus_bypasses_monoloader_and_uses_ffmpeg(self):
        def forbidden_monoloader(*args, **kwargs):
            raise AssertionError('MonoLoader must not be called for opus')

        expected = np.array([0.25, -0.5], dtype=np.float32)
        with mock.patch.dict(sys.modules, fake_essentia(forbidden_monoloader)):
            with mock.patch.object(core.subprocess, 'run',
                                   return_value=ffmpeg_result(expected)) as run:
                audio = core.decode_audio(Path('Artist/Album/track.opus'))

        np.testing.assert_array_equal(audio, expected)
        cmd = run.call_args.args[0]
        self.assertEqual(cmd[0], 'ffmpeg')
        self.assertIn('-f', cmd)
        self.assertEqual(cmd[cmd.index('-f') + 1], 'f32le')
        self.assertEqual(cmd[cmd.index('-ac') + 1], '1')
        self.assertEqual(cmd[cmd.index('-ar') + 1], str(schema.SAMPLE_RATE))

    def test_non_opus_uses_monoloader(self):
        expected = np.array([0.5, 0.75], dtype=np.float32)
        calls = []

        def mono_loader(filename, sampleRate):
            calls.append((filename, sampleRate))
            return lambda: expected

        with mock.patch.dict(sys.modules, fake_essentia(mono_loader)):
            with mock.patch.object(core.subprocess, 'run',
                                   side_effect=AssertionError('ffmpeg not used')):
                audio = core.decode_audio(Path('Artist/Album/track.flac'))

        np.testing.assert_array_equal(audio, expected)
        self.assertEqual(calls, [('Artist/Album/track.flac', schema.SAMPLE_RATE)])

    def test_non_opus_monoloader_exception_falls_back_to_ffmpeg(self):
        def failing_monoloader(*args, **kwargs):
            raise RuntimeError('codec unsupported')

        expected = np.array([-0.25, 0.125], dtype=np.float32)
        with mock.patch.dict(sys.modules, fake_essentia(failing_monoloader)):
            with mock.patch.object(core.subprocess, 'run',
                                   return_value=ffmpeg_result(expected)) as run:
                audio = core.decode_audio(Path('Artist/Album/track.m4a'))

        np.testing.assert_array_equal(audio, expected)
        run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
