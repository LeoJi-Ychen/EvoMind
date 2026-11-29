from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from multimodal.encoder import MediaEncoder
from multimodal.hub import SpecialistModelHub
from multimodal.studio import MediaStudio
from multimodal.validation import evaluate_subject_analysis, is_chicken_prompt
from multimodal.vision import QwenVisionAnalyzer


class EvidenceParsingTests(unittest.TestCase):
    def test_chicken_words_do_not_match_then_or_negative_presence(self) -> None:
        self.assertFalse(is_chicken_prompt("Ancient Chinese beauty spins, then lowers her hands"))
        self.assertTrue(is_chicken_prompt("two chickens and a hen"))
        result = evaluate_subject_analysis("There are no visible chickens in the image.", True, False)
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["positive_evidence"])
        self.assertFalse(result["count_conflict"])

    def test_multiframe_presence_conflict_is_review_not_false_absence(self) -> None:
        result = evaluate_subject_analysis(
            "frame 1: one person; frame 2: no person; frame 3: one person", False, False,
        )
        self.assertEqual(result["status"], "review")
        self.assertTrue(result["count_conflict"])
        absent = evaluate_subject_analysis("frame 1: no person; frame 2: no person", False, False)
        self.assertEqual(absent["status"], "failed")

    def test_shorter_dance_scenes_keep_duration_budget(self) -> None:
        self.assertEqual(MediaStudio.recommended_scene_count("古风美女跳舞", 10.0, "native_ltx"), 5)
        counts = MediaStudio._scene_frame_counts(2.0, 5, 8, 10.0)
        self.assertEqual(counts, [17, 17, 17, 17, 9])
        self.assertLessEqual(abs(sum(counts) / 8 - 10.0), 0.5)


class VisionAdapterTests(unittest.TestCase):
    def test_qwen25_uses_local_auto_class_from_config(self) -> None:
        import torch
        from types import SimpleNamespace
        from unittest.mock import patch
        class Model(torch.nn.Module):
            def __init__(self, config):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(1))
            @classmethod
            def from_config(cls, config):
                return cls(config)
        class File:
            def __init__(self, path):
                self.path = path
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return None
            def keys(self):
                return ["weight"]
            def get_tensor(self, key):
                return torch.ones(1)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "model.safetensors.index.json").write_text(json.dumps({
                "weight_map": {"weight": "model.safetensors"},
            }), encoding="utf-8")
            config = SimpleNamespace(model_type="qwen2_5_vl", architectures=["Qwen2_5_VLForConditionalGeneration"])
            with patch("transformers.AutoConfig.from_pretrained", return_value=config), patch(
                "transformers.AutoModelForImageTextToText", Model,
            ), patch("multimodal.vision.SafeTensorFile", File), patch(
                "accelerate.utils.set_module_tensor_to_device",
            ) as setter:
                setter.side_effect = lambda module, name, device, **kwargs: module._parameters.__setitem__(
                    name, torch.nn.Parameter(kwargs["value"].to(device=device, dtype=kwargs["dtype"]), requires_grad=False),
                )
                analyzer = QwenVisionAnalyzer(root)
                model = analyzer._stream_load(torch.float16, "cpu")
            self.assertIsInstance(model, Model)
            self.assertEqual(analyzer.model_architecture, "Qwen2_5_VLForConditionalGeneration")


class T5DeviceTests(unittest.TestCase):
    @staticmethod
    def _encoder(root: Path, device: str):
        from safetensors.torch import save_file
        from transformers import T5Config, T5EncoderModel
        from models.base import ModelState
        from multimodal.streaming_text import StreamingT5Encoder
        from tests.test_v15_drama import FakeTokenizer
        import torch
        config = T5Config(
            d_model=16, d_kv=4, d_ff=32, num_layers=2, num_decoder_layers=2,
            num_heads=4, vocab_size=32, relative_attention_num_buckets=8,
        )
        torch.manual_seed(7)
        model = T5EncoderModel(config).eval()
        directory = root / "model" / "text_encoder"
        directory.mkdir(parents=True, exist_ok=True)
        save_file(
            {key: value for key, value in model.state_dict().items() if key != "encoder.embed_tokens.weight"},
            str(directory / "model-00001-of-00004.safetensors"),
        )
        encoder = StreamingT5Encoder(root / "model", root / f"cache_{device}", device=device)
        encoder.config = config
        encoder.tokenizer = FakeTokenizer()
        encoder.dtype = torch.float32
        encoder._state = ModelState.READY
        encoder.device = device
        return encoder

    @unittest.skipUnless(__import__("torch").cuda.is_available(), "需要 CUDA")
    def test_small_gpu_encoder_matches_cpu(self) -> None:
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cpu = self._encoder(root, "cpu")
            gpu = self._encoder(root, "cuda")
            expected = cpu.encode("test")["embeddings"]
            actual = gpu.encode("test")["embeddings"]
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            self.assertEqual(actual.device.type, "cpu")

    def test_changed_cache_directory_is_created_before_save(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            encoder = self._encoder(root, "cpu")
            encoder.cache_directory = root / "changed" / "nested"
            result = encoder.encode("test")
            self.assertTrue((encoder.cache_directory / f"{result['text_sha256']}.pt").is_file())

    def test_cuda_allocation_failure_falls_back_to_cpu(self) -> None:
        import torch
        with tempfile.TemporaryDirectory() as temporary:
            encoder = self._encoder(Path(temporary), "cpu")
            encoder.device = "cuda"
            original = encoder._embedding
            calls = []
            def limited():
                if not calls:
                    calls.append(True)
                    raise torch.OutOfMemoryError("CUDA out of memory")
                return original()
            encoder._embedding = limited
            result = encoder.encode("test")
            self.assertEqual(result["embeddings"].shape, (1, 128, 16))
            self.assertTrue(encoder.gpu_fallback)
            self.assertEqual(encoder.device, "cpu")
            self.assertEqual(calls, [True])


class ModelReuseTests(unittest.TestCase):
    def test_same_active_model_is_reused_without_second_load(self) -> None:
        hub = SpecialistModelHub(lambda: False, lambda: None)
        unloads = []
        model = type("Model", (), {"unload": lambda self: unloads.append(True)})()
        loads = []
        def loader():
            loads.append(model)
            return model
        result = hub.run("vision", loader, lambda active: hub.run("vision", loader, lambda same: same))
        self.assertIs(result, model)
        self.assertEqual(len(loads), 1)
        self.assertEqual(hub.model_load_calls, 1)
        self.assertEqual(hub.reused_active_calls, 1)
        self.assertEqual(unloads, [True])
        self.assertIsNone(hub.active_name)

    def test_scene_sampler_includes_real_first_and_last_frames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            path = root / "colors.mp4"
            frames = [np.full((64, 64, 3), index * 20, dtype=np.uint8) for index in range(9)]
            MediaEncoder.write_mp4_frames(frames, path, 8, 9)
            sampled = QwenVisionAnalyzer._sample_frames(path, 3, include_last=True)
            self.assertEqual(len(sampled), 3)
            means = [float(np.asarray(image).mean()) for image in sampled]
            self.assertLess(means[0], 5)
            self.assertGreater(means[-1], 150)
            self.assertGreater(means[-1], means[0])

    def test_batch_scene_validation_loads_vision_once(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            MediaEncoder.configure_temp_root(root / "tmp")
            destination = root / "movie.mp4"
            records = []
            for index in (1, 2):
                path = root / "movie" / f"scene_{index}.mp4"
                frames = [np.full((64, 64, 3), 40 + index * 20, dtype=np.uint8) for _ in range(3)]
                MediaEncoder.write_mp4_frames(frames, path, 8, 3)
                records.append({"scene_id": f"scene_{index}", "clip_path": str(path), "frame_count": 3})
            destination.with_suffix(".drama.json").write_text(json.dumps({"scenes": records}), encoding="utf-8")
            unloads = []
            class Vision:
                def load(self):
                    return self
                def analyze_scene(self, path, question, frame_count):
                    self.path = path
                    return "frame 1: one person; frame 2: one person; frame 3: one person"
                def unload(self):
                    unloads.append(True)
            hub = SpecialistModelHub(lambda: False, lambda: None)
            studio = MediaStudio(
                hub, lambda: None, "image", "tts", vision_model_path="vision",
                data_directory=root / "data/media",
            )
            studio._current_task_id = "batch"
            from unittest.mock import patch
            with patch("multimodal.vision.QwenVisionAnalyzer", return_value=Vision()):
                studio._validate_drama_subjects(destination, [
                    {"image_prompt": "a woman dancing", "motion_prompt": "then she bows"},
                    {"image_prompt": "the same woman dancing", "motion_prompt": "she finishes"},
                ])
            self.assertEqual(hub.model_load_calls, 1)
            self.assertEqual(hub.reused_active_calls, 2)
            self.assertEqual(unloads, [True])
            self.assertTrue(all(item["status"] == "passed" for item in studio._subject_validation))
            self.assertTrue((root / "data/media/batch/subject_validation.json").is_file())


if __name__ == "__main__":
    unittest.main()
