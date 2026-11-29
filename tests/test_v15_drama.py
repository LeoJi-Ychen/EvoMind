from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from multimodal.drama import DramaPlan, DramaProducer, DramaScene
from multimodal.encoder import MediaEncoder
from multimodal.errors import MediaGenerationError
from multimodal.native_video import NativeVideoBackend
from multimodal.streaming_text import StreamingT5Encoder
from multimodal.studio import MediaStudio
from multimodal.hub import SpecialistModelHub


class FakeTokenizer:
    def __call__(self, text, **kwargs):
        ids = torch.ones((1, 128), dtype=torch.long)
        return {"input_ids": ids, "attention_mask": ids}


class FakeEncoder:
    def __init__(self) -> None:
        self.calls = []

    def initialize(self):
        return None

    def encode(self, text, allow_empty=False):
        self.calls.append((text, allow_empty))
        return {
            "embeddings": torch.zeros((1, 128, 4096), dtype=torch.float32),
            "attention_mask": torch.ones((1, 128), dtype=torch.bool),
        }

    def close(self):
        return None

    def status(self):
        return {"strategy": "test_double"}


class FakePipeline:
    def __call__(self, **kwargs):
        assert kwargs["prompt_embeds"] is not None
        return SimpleNamespace(frames=[np.zeros((9, 320, 512, 3), dtype=np.uint8)])


class FakeClipBackend:
    def __init__(self) -> None:
        self.offload_mode = "sequential"
        self.references = []
        self.prepared_prompts = []

    def prepare_conditioning(self, prompt, stage_progress=None):
        self.prepared_prompts.append(prompt)
        return {"source_token_count": 10}

    def generate(self, prompt, reference_image=None, **kwargs):
        self.references.append(reference_image)
        frames = np.full((kwargs["num_frames"], 320, 512, 3), 127, dtype=np.uint8)
        return {
            "frames": frames, "fps": kwargs["frame_rate"], "seed": kwargs["seed"],
            "steps": kwargs["num_inference_steps"], "backend": "ltx_image_to_video", "native_motion": True,
            "encoder": "fake_streaming", "offload_mode": "sequential", "elapsed_seconds": 0.01,
        }

    def load(self):
        return None

    def status(self):
        return {"state": "loaded", "backend": "test_ltx"}


class StreamingEncoderTests(unittest.TestCase):
    def test_layer_protocol_and_local_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            encoder = StreamingT5Encoder(root / "model", root / "embeddings")
            encoder.config = SimpleNamespace(num_layers=1, d_model=16, layer_norm_epsilon=1e-6)
            encoder.tokenizer = FakeTokenizer()
            encoder.dtype = torch.float32
            encoder._state = encoder._state.READY
            calls = []
            encoder._build_index = lambda: {"dummy": root / "none"}
            encoder._embedding = lambda: torch.nn.Embedding(32, 16)

            class IdentityBlock:
                def __call__(self, hidden_states, **kwargs):
                    calls.append(kwargs["cache_position"].shape[0])
                    return hidden_states, torch.zeros(1, 4, 128, 128)

            encoder._block = lambda index: IdentityBlock()
            encoder._final_norm = lambda: torch.nn.Identity()
            first = encoder.encode("test")
            second = encoder.encode("test")
            self.assertEqual(first["embeddings"].shape, (1, 128, 16))
            self.assertEqual(second["text_sha256"], first["text_sha256"])
            self.assertEqual(calls, [128])
            self.assertEqual(len(list((root / "embeddings").glob("*.pt"))), 1)
            self.assertEqual(encoder.status()["cached_embeddings"], 1)

    def test_small_streaming_encoder_matches_full_t5_stack(self) -> None:
        from safetensors.torch import save_file
        from transformers import T5Config, T5EncoderModel
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = T5Config(
                d_model=16, d_kv=4, d_ff=32, num_layers=2, num_decoder_layers=2,
                num_heads=4, vocab_size=32, relative_attention_num_buckets=8,
            )
            model = T5EncoderModel(config).eval()
            directory = root / "model" / "text_encoder"
            directory.mkdir(parents=True)
            save_file(
                {key: value for key, value in model.state_dict().items() if key != "encoder.embed_tokens.weight"},
                str(directory / "model-00001-of-00004.safetensors"),
            )
            encoder = StreamingT5Encoder(root / "model", root / "embeddings")
            encoder.config = config
            encoder.tokenizer = FakeTokenizer()
            encoder.dtype = torch.float32
            encoder._state = encoder._state.READY
            actual = encoder.encode("test")["embeddings"]
            with torch.inference_mode():
                expected = model(
                    input_ids=torch.ones((1, 128), dtype=torch.long),
                    attention_mask=torch.ones((1, 128), dtype=torch.long),
                ).last_hidden_state
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_safe_tensor_file_returns_independent_values(self) -> None:
        from safetensors.torch import save_file
        from multimodal.safetensors_io import SafeTensorFile
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "weights.safetensors"
            expected = torch.arange(6, dtype=torch.float32).reshape(2, 3)
            save_file({"matrix": expected, "flag": torch.tensor([True])}, str(path))
            with SafeTensorFile(path) as handle:
                self.assertEqual(set(handle.keys()), {"matrix", "flag"})
                actual = handle.get_tensor("matrix")
                self.assertTrue(torch.equal(actual, expected))
                actual[0, 0] = 99
                self.assertTrue(torch.equal(handle.get_tensor("matrix"), expected))
                self.assertTrue(bool(handle.get_tensor("flag")[0]))

    def test_position_bias_can_flow_between_layers(self) -> None:
        from transformers import T5Config
        from transformers.models.t5.modeling_t5 import T5Block
        config = T5Config(d_model=16, d_kv=4, d_ff=32, num_layers=1, num_heads=4, vocab_size=32, relative_attention_num_buckets=8, is_decoder=False)
        block = T5Block(config, has_relative_attention_bias=True).eval()
        output = block(
            torch.randn(1, 2, 16), attention_mask=torch.ones(1, 1, 1, 2),
            cache_position=torch.arange(2), return_dict=False,
        )
        self.assertEqual(len(output), 2)
        self.assertIsNotNone(output[1])


class NativeProtocolTests(unittest.TestCase):
    def test_distilled_schedule_ends_at_zero(self) -> None:
        from multimodal.ltx_scheduler import LTXDistilledScheduler
        scheduler = LTXDistilledScheduler()
        scheduler.set_timesteps(timesteps=list(LTXDistilledScheduler.TIMESTEPS), mu=1.2)
        self.assertEqual(len(scheduler.timesteps), 8)
        self.assertAlmostEqual(float(scheduler.timesteps[0]), 1000.0)
        self.assertAlmostEqual(float(scheduler.timesteps[-1]), 421.9, places=3)
        self.assertEqual(float(scheduler.sigmas[-1]), 0.0)
        with self.assertRaises(ValueError):
            scheduler.set_timesteps(timesteps=[1.0, 0.0])

    def test_non_distilled_step_count_is_rejected_before_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            encoder = FakeEncoder()
            backend = NativeVideoBackend(Path(temporary), encoder=encoder)
            with self.assertRaises(ValueError):
                backend.generate("test", num_inference_steps=4)
            self.assertEqual(encoder.calls, [])

    def test_original_checkpoint_is_selected_for_stable_bf16_runtime(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / "ltxv-2b-0.9.8-distilled-fp8.safetensors").touch()
            (directory / "ltxv-2b-0.9.8-distilled-fp16.safetensors").touch()
            backend = NativeVideoBackend(directory, encoder=FakeEncoder())
            self.assertEqual(backend.checkpoint_path.name, "ltxv-2b-0.9.8-distilled-fp8.safetensors")

    def test_backend_passes_precomputed_embeddings_and_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            encoder = FakeEncoder()
            backend = NativeVideoBackend(Path(temporary), encoder=encoder)
            backend._state = backend._state.LOADED
            backend.pipeline = FakePipeline()
            backend.dtype = torch.float32
            backend.load = lambda: self.fail("预加载的管道不应被替换")
            result = backend.generate("two chickens playing basketball", negative_prompt="")
            self.assertEqual(result["frames"].shape, (9, 320, 512, 3))
            self.assertTrue(result["native_motion"])
            self.assertEqual(result["encoder"], "layer_streaming_t5_encoder")
            self.assertEqual(encoder.calls, [("two chickens playing basketball", False)])
            self.assertEqual(result["guidance_scale"], 1.0)

    def test_prepared_prompt_does_not_compact_again_inside_backend(self) -> None:
        encoder = FakeEncoder()
        encoder._source_token_count = lambda text: 140 if text == "long prompt" else 80
        backend = NativeVideoBackend("unused", encoder=encoder)
        calls = []
        backend.prompt_compactor = lambda prompt: calls.append(prompt) or "short prompt"
        prepared = backend.prepare_prompt("long prompt")
        backend._state = backend._state.LOADED
        backend.pipeline = FakePipeline()
        backend.dtype = torch.float32
        backend.load = lambda progress=None: self.fail("预加载的管道不应被替换")
        result = backend.generate(prepared)
        self.assertEqual(prepared, "short prompt")
        self.assertEqual(calls, ["long prompt"])
        self.assertEqual(result["prompt_compaction"]["method"], "local_model_compaction")
        self.assertEqual(encoder.calls, [("short prompt", False)])

    def test_uint8_conversion_matches_original_in_bounded_chunks(self) -> None:
        from diffusers.video_processor import VideoProcessor
        from multimodal.native_video import _uint8_video_frames
        processor = VideoProcessor()
        video = torch.linspace(-1, 1, 1 * 3 * 9 * 4 * 6).reshape(1, 3, 9, 4, 6)
        expected = (np.clip(processor.postprocess_video(video, output_type="np"), 0, 1) * 255).round().astype(np.uint8)
        original = processor.postprocess
        sizes = []
        def tracked(image, **kwargs):
            sizes.append(image.shape[0])
            return original(image, **kwargs)
        processor.postprocess = tracked
        actual = _uint8_video_frames(processor, video)
        self.assertEqual(actual.dtype, np.uint8)
        self.assertEqual(actual.shape, (1, 9, 4, 6, 3))
        np.testing.assert_array_equal(actual, expected)
        self.assertEqual(sizes, [4, 4, 1])

    def test_streaming_mp4_audio_padding_and_motion_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "data" / "tmp")
            rate = 44100
            samples = (0.1 * np.sin(np.arange(rate * 2) * 0.02)).astype(np.float32)
            audio = root / "voice.mp3"
            MediaEncoder.write_mp3(samples, rate, audio)
            frames = (np.full((320, 512, 3), index * 10, dtype=np.uint8) for index in range(9))
            result = MediaEncoder.write_mp4_frames(frames, root / "movie.mp4", 8, 9, audio)
            self.assertEqual(result["source_frame_count"], 9)
            self.assertGreaterEqual(result["frame_count"], 16)
            self.assertEqual((result["width"], result["height"]), (512, 320))
            self.assertEqual({stream["codec"] for stream in result["streams"]}, {"h264", "aac"})
            from multimodal.continuity import TemporalContinuityController
            identical = np.zeros((2, 32, 32, 3), dtype=np.uint8)
            self.assertFalse(TemporalContinuityController.measure_motion(identical)["motion_detected"])
            changed = identical.copy()
            changed[1, :, :, :] = 255
            self.assertTrue(TemporalContinuityController.measure_motion(changed)["motion_detected"])
            with self.assertRaises(ValueError):
                MediaEncoder.write_mp4_frames(iter([np.zeros((9, 512, 320, 3), dtype=np.uint8)]), root / "bad.mp4", 8, 1)
            self.assertFalse((root / "bad.mp4").exists())

    def test_checkpoint_reader_owns_tensor_memory_without_second_clone(self) -> None:
        from multimodal.native_video import _SafeTensorCheckpoint
        class Handle:
            def __init__(self):
                self.calls = 0
                self.tensor = torch.tensor([1.0])
            def keys(self):
                return ["weight"]
            def get_tensor(self, key, copy=True):
                self.calls += 1
                return self.tensor.clone() if copy else self.tensor
        handle = Handle()
        weights = _SafeTensorCheckpoint(handle)
        loaded = weights.pop("weight")
        self.assertEqual(handle.calls, 1)
        self.assertNotEqual(loaded.data_ptr(), handle.tensor.data_ptr())
        self.assertEqual(len(weights), 0)
        with self.assertRaises(KeyError):
            weights.pop("weight")

    def test_vae_progress_is_reported_and_hook_is_removed(self) -> None:
        from multimodal.native_video import _vae_decode_progress
        pipeline = SimpleNamespace(vae=SimpleNamespace(decoder=torch.nn.Identity()))
        messages = []
        with _vae_decode_progress(pipeline, messages.append):
            pipeline.vae.decoder(torch.zeros(1))
        self.assertEqual(messages, ["VAE 空间分块解码完成"])
        pipeline.vae.decoder(torch.zeros(1))
        self.assertEqual(len(messages), 1)

    def test_native_unload_removes_offload_hooks(self) -> None:
        class Pipeline:
            def __init__(self):
                self.hooks_removed = False
                self.device = None
            def remove_all_hooks(self):
                self.hooks_removed = True
            def to(self, device):
                self.device = device
        backend = NativeVideoBackend("unused", encoder=FakeEncoder())
        pipeline = Pipeline()
        backend.pipeline = pipeline
        backend.unload()
        self.assertTrue(pipeline.hooks_removed)
        self.assertEqual(pipeline.device, "cpu")
        self.assertIsNone(backend.pipeline)
        self.assertEqual(backend.status()["state"], "unloaded")

    def test_truncated_prompt_is_rejected_before_model_loading(self) -> None:
        encoder = FakeEncoder()
        original = encoder.encode
        encoder.encode = lambda text, allow_empty=False: {
            **original(text, allow_empty), "truncated": True, "source_token_count": 140,
        }
        backend = NativeVideoBackend("unused", encoder=encoder)
        backend.load = lambda: self.fail("不应在拒绝长提示后加载视频模型")
        with self.assertRaisesRegex(ValueError, "128"):
            backend.generate("long prompt")

    def test_drama_export_and_previous_frame_conditioning(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "data" / "tmp")
            backend = FakeClipBackend()
            plan = DramaPlan(
                "test", "two chickens play basketball", "two consistent chicken birds in a barn",
                [
                    DramaScene("scene_1", "two chickens", "two chickens dribble"),
                    DramaScene("scene_2", "same chickens", "the same chickens shoot"),
                ],
            )
            result = DramaProducer(backend).produce(plan, root / "native.mp4")
            self.assertTrue((root / "native.mp4").is_file())
            self.assertEqual(result["backend"], "ltx_image_to_video")
            self.assertEqual(result["scene_count"], 2)
            self.assertEqual(result["frame_count"], 18)
            self.assertEqual(Path(result["scenes"][0]["clip_path"]), root / "native" / "scene_1.mp4")
            self.assertTrue(result["scenes"][1]["previous_frame_conditioning"])
            self.assertIsNotNone(backend.references[1])
            self.assertEqual(backend.prepared_prompts, ["two chickens dribble", "the same chickens shoot"])
            self.assertTrue((root / "native.drama.json").is_file())
            self.assertIn("h264", MediaEncoder.probe(root / "native.mp4")["streams"][0]["codec"])
            json.dumps(result["scenes"], ensure_ascii=False)
            (root / "native" / "scene_2_last.png").unlink(missing_ok=True)
            resumed = FakeClipBackend()
            resumed.generate = lambda *args, **kwargs: self.fail("已验证分场不应重新生成")
            restored = DramaProducer(resumed).produce(plan, root / "native.mp4")
            self.assertTrue((root / "native" / "scene_2_last.png").is_file())
            self.assertEqual(restored["scene_count"], 2)
            self.assertEqual(restored["frame_count"], 18)

    def test_missing_native_backend_is_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            studio = MediaStudio(
                SpecialistModelHub(lambda: False, lambda: None), lambda: None,
                Path(temporary) / "image", Path(temporary) / "tts",
            )
            with self.assertRaises(MediaGenerationError) as error:
                studio.generate_drama("test", Path(temporary) / "out.mp4")
            self.assertEqual(error.exception.code, "NATIVE_VIDEO_UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
