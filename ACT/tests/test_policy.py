"""Contract tests plus optional real official-ACT forward/checkpoint tests."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace

from nexarm_act.policy import (ACTION_NAMES, ACTION_UNITS, COUNT_NAMES, IMAGE_KEY, WRIST_IMAGE_KEY, LEROBOT_COMMIT,
                               LEROBOT_VERSION, STATE_KEY, validate_metadata)
from nexarm_act.train import TrainConfig, chunk_indices, episode_split


def metadata():
    return {"schema_version": 1, "dataset_version": "v2.1",
            "lerobot_version": LEROBOT_VERSION, "lerobot_commit": LEROBOT_COMMIT,
            "action_convention": "absolute_cartesian_pose",
            "state_convention": "measured_cartesian_pose",
            "coordinate_frame": "nexarm_controller_base",
            "state_action_names": list(ACTION_NAMES), "units": list(ACTION_UNITS),
            "camera_key": IMAGE_KEY, "color_space": "RGB",
            "image_shape": [32, 32, 3], "fps": 10}


class PolicyContractTests(unittest.TestCase):
    def test_servo_count_contract_is_explicit_and_not_cartesian(self):
        count_meta = {**metadata(), "control_mode": "servo_counts",
                      "action_convention": "absolute_servo_counts",
                      "state_convention": "measured_servo_counts",
                      "coordinate_frame": "nexarm_servo_registers",
                      "state_action_names": list(COUNT_NAMES), "units": ["raw_count"] * 6}
        self.assertEqual(validate_metadata(count_meta)["control_mode"], "servo_counts")
        self.assertEqual(validate_metadata(metadata())["control_mode"], "cartesian_pose")
        for key, value in [("units", list(ACTION_UNITS)),
                           ("state_action_names", list(ACTION_NAMES)),
                           ("action_convention", "absolute_cartesian_pose"),
                           ("control_mode", "unsupported")]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_metadata({**count_meta, key: value})

    def test_measured_cartesian_contract_rejects_joint_or_delta_actions(self):
        self.assertEqual(validate_metadata(metadata())["state_action_names"], list(ACTION_NAMES))
        for key, value in [("action_convention", "joint_position"),
                           ("action_convention", "delta_cartesian_pose"),
                           ("units", ["m"] * 6), ("color_space", "BGR"),
                           ("image_shape", [3, 32, 32]), ("fps", float("nan"))]:
            invalid = {**metadata(), key: value}
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                validate_metadata(invalid)

    def test_split_is_episode_disjoint_and_reproducible(self):
        ids = [0, 2, 5, 10, 11, 12, 20, 25, 30, 100]
        split = episode_split(ids, seed=19)
        self.assertEqual(split, episode_split(list(reversed(ids)), seed=19))
        a, b, c = map(set, [split["train"], split["validation"], split["test"]])
        self.assertEqual(a | b | c, set(ids))
        self.assertFalse(a & b or a & c or b & c)
        with self.assertRaises(ValueError):
            episode_split([0, 1])

    def test_last_action_is_padded_and_never_reads_next_episode(self):
        indices, padding = chunk_indices(4, 6, 5)
        self.assertEqual(indices, [4, 5, 5, 5, 5])
        self.assertEqual(padding, [False, False, True, True, True])
        indices, padding = chunk_indices(5, 6, 3)
        self.assertEqual(indices, [5, 5, 5])
        self.assertEqual(padding, [False, True, True])

    def test_explicit_overfit_split_uses_every_episode_without_fake_holdouts(self):
        self.assertEqual(episode_split([4, 0, 2, 1, 3], overfit=True),
                         {"train": [0, 1, 2, 3, 4], "validation": [], "test": []})
        self.assertEqual(episode_split([7], overfit=True)["train"], [7])
        for ids in ([], [1, 1]):
            with self.assertRaises(ValueError):
                episode_split(ids, overfit=True)

    def test_training_config_disallows_overriding_features_and_loss(self):
        for architecture in ({"input_features": {}}, {"use_vae": False}, {"normalization_mapping": {}}):
            with self.subTest(architecture=architecture), self.assertRaises(ValueError):
                TrainConfig("data", "local/shoes", "out", architecture=architecture).validate()


_HAS_TRAIN = all(importlib.util.find_spec(name) is not None for name in ("torch", "lerobot", "numpy"))


@unittest.skipUnless(_HAS_TRAIN, "Install .[pipeline] to exercise official ACT")
class OfficialACTTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        import torch
        torch.set_num_threads(1)
        self.stats = {
            STATE_KEY: {"mean": np.zeros(6, dtype=np.float32), "std": np.ones(6, dtype=np.float32)},
            "action": {"mean": np.asarray([100, 50, 200, 30, -10, 20], dtype=np.float32),
                       "std": np.asarray([10, 20, 30, 4, 5, 6], dtype=np.float32)},
            IMAGE_KEY: {"mean": np.full((3, 1, 1), 0.5, dtype=np.float32),
                        "std": np.full((3, 1, 1), 0.2, dtype=np.float32)}}
        self.options = {"image_shape": [3, 32, 32], "chunk_size": 3, "n_action_steps": 1,
                        "pretrained_backbone_weights": None, "use_vae": True,
                        "dim_model": 32, "n_heads": 4, "dim_feedforward": 64,
                        "n_encoder_layers": 1, "n_decoder_layers": 1,
                        "latent_dim": 4, "n_vae_encoder_layers": 1, "dropout": 0.0}

    def test_official_loss_backward_and_heldout_validation_are_finite(self):
        import torch
        from nexarm_act.policy import build_policy
        from nexarm_act.train import _validation
        policy = build_policy(self.options, self.stats)
        batch = {STATE_KEY: torch.zeros(2, 6), IMAGE_KEY: torch.rand(2, 3, 32, 32),
                 "action": torch.tensor(self.stats["action"]["mean"]).repeat(2, 3, 1),
                 "action_is_pad": torch.tensor([[False, False, True], [False, True, True]])}
        policy.train()
        loss, metrics = policy(batch)
        self.assertTrue(torch.isfinite(loss))
        self.assertIn("l1_loss", metrics)
        self.assertIn("kld_loss", metrics)
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in policy.parameters()))
        result = _validation(policy, [batch], torch.device("cpu"), seed=5)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in result.values()))
        self.assertEqual(result, _validation(policy, [batch], torch.device("cpu"), seed=5))
        self.assertTrue(policy.training)

    def test_dual_camera_official_act_checkpoint_roundtrip(self):
        import numpy as np
        import torch
        from nexarm_act.policy import ACTInference,build_policy
        from nexarm_act.train import _to_json_stats
        keys=[IMAGE_KEY,WRIST_IMAGE_KEY]
        options={**self.options,'camera_keys':keys}
        stats={**self.stats,WRIST_IMAGE_KEY:{'mean':np.full((3,1,1),.4,np.float32),
                                             'std':np.full((3,1,1),.25,np.float32)}}
        policy=build_policy(options,stats)
        batch={STATE_KEY:torch.zeros(2,6),IMAGE_KEY:torch.rand(2,3,32,32),
            WRIST_IMAGE_KEY:torch.rand(2,3,32,32),
            'action':torch.zeros(2,3,6),'action_is_pad':torch.zeros(2,3,dtype=torch.bool)}
        loss,_=policy(batch);loss.backward()
        self.assertTrue(torch.isfinite(loss))
        policy.model.action_head.weight.data.zero_();policy.model.action_head.bias.data.zero_()
        count_meta={**metadata(),'control_mode':'servo_counts',
            'action_convention':'absolute_servo_counts','state_convention':'measured_servo_counts',
            'coordinate_frame':'nexarm_servo_registers','state_action_names':list(COUNT_NAMES),
            'units':['raw_count']*6,'camera_keys':keys}
        with tempfile.TemporaryDirectory() as directory:
            folder=Path(directory)
            for name,value in [('metadata.json',count_meta),('policy_config.json',options),
                ('normalization.json',_to_json_stats(stats))]:
                (folder/name).write_text(json.dumps(value))
            torch.save({'checkpoint_schema':1,'policy':policy.state_dict()},folder/'policy.pt')
            inference=ACTInference(folder,expected_control_mode='servo_counts',cpu_threads=1)
            obs={STATE_KEY:np.zeros(6,np.float32),IMAGE_KEY:np.zeros((32,32,3),np.uint8),
                 WRIST_IMAGE_KEY:np.full((32,32,3),255,np.uint8)}
            self.assertEqual(inference.propose(obs).shape,(3,6))
            with self.assertRaises(KeyError):inference.propose({k:v for k,v in obs.items() if k!=WRIST_IMAGE_KEY})

    def test_action_chunk_dataset_handles_original_episode_ids_and_padding(self):
        import torch
        from nexarm_act.train import ActionChunkDataset
        class FakeDataset:
            hf_dataset = {"action": [torch.full((6,), x, dtype=torch.float32) for x in [1, 2, 100, 200, 300]],
                          "episode_index": [torch.tensor(i) for i in [4, 4, 19, 19, 19]]}
            def __getitem__(self, index):
                return {STATE_KEY: torch.zeros(6), IMAGE_KEY: torch.zeros(3, 32, 32)}
        data = ActionChunkDataset(FakeDataset(), 4, (32, 32))
        self.assertEqual(data[1]["action"][:, 0].tolist(), [2, 2, 2, 2])
        self.assertEqual(data[1]["action_is_pad"].tolist(), [False, True, True, True])
        self.assertEqual(data[2]["action"][:, 0].tolist(), [100, 200, 300, 300])

    def test_training_stats_exclude_heldout_outlier(self):
        import numpy as np
        from nexarm_act.train import _train_only_stats
        def episode(mean):
            return {key: {"mean": np.full(shape, mean, dtype=np.float32),
                          "std": np.zeros(shape, dtype=np.float32),
                          "min": np.full(shape, mean, dtype=np.float32),
                          "max": np.full(shape, mean, dtype=np.float32),
                          "count": np.array([2])}
                    for key, shape in [(STATE_KEY, (6,)), ("action", (6,)), (IMAGE_KEY, (3, 1, 1))]}
        class Meta:
            episodes_stats = {0: episode(1), 4: episode(3), 19: episode(10000)}
        stats = _train_only_stats(Meta(), [0, 4])
        np.testing.assert_allclose(stats["action"]["mean"], 2)
        np.testing.assert_allclose(stats["action"]["std"], 1)

    def test_checkpoint_roundtrip_and_output_is_unnormalized(self):
        import numpy as np
        import torch
        from nexarm_act.policy import ACTInference, build_policy
        from nexarm_act.train import _to_json_stats
        policy = build_policy(self.options, self.stats)
        # A zero final head predicts normalized zero; correct public output is
        # the recorded training mean, in NexArm's mm and degree units.
        policy.model.action_head.weight.data.zero_()
        policy.model.action_head.bias.data.zero_()
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for name, value in [("metadata.json", metadata()), ("policy_config.json", self.options),
                                ("normalization.json", _to_json_stats(self.stats))]:
                (folder / name).write_text(json.dumps(value))
            torch.save({"checkpoint_schema": 1, "policy": policy.state_dict()}, folder / "policy.pt")
            inference = ACTInference(folder, expected_fps=10, expected_image_shape=(32, 32, 3))
            observation = {STATE_KEY: np.zeros(6, dtype=np.float32), IMAGE_KEY: np.zeros((32, 32, 3), dtype=np.uint8)}
            actions = inference.propose(observation)
            self.assertEqual(actions.shape, (3, 6))
            np.testing.assert_allclose(actions, np.tile(self.stats["action"]["mean"], (3, 1)))
            with self.assertRaises(ValueError):
                ACTInference(folder, expected_fps=20)
            with self.assertRaises(ValueError):
                inference.propose({**observation, IMAGE_KEY: observation[IMAGE_KEY].astype(np.float32)})
            with self.assertRaises(ValueError):
                inference.propose({**observation, STATE_KEY: np.zeros(7, dtype=np.float32)})
            with self.assertRaises(ValueError):
                inference.propose({**observation, STATE_KEY: np.full(6, np.nan, dtype=np.float32)})
            count_meta = {**metadata(), "control_mode": "servo_counts",
                          "action_convention": "absolute_servo_counts",
                          "state_convention": "measured_servo_counts",
                          "coordinate_frame": "nexarm_servo_registers",
                          "state_action_names": list(COUNT_NAMES), "units": ["raw_count"] * 6}
            (folder / "metadata.json").write_text(json.dumps(count_meta))
            counts = ACTInference(folder, expected_control_mode="servo_counts")
            self.assertEqual(counts.metadata["state_action_names"], list(COUNT_NAMES))
            np.testing.assert_allclose(counts.propose(observation), actions)
            with self.assertRaises(ValueError):
                ACTInference(folder, expected_control_mode="cartesian_pose")
            from nexarm_act.dataset import CONTROL_MODES
            binary_metadata = {**count_meta, 'control_mode':'servo_counts_binary_gripper',
                               **CONTROL_MODES['servo_counts_binary_gripper']}
            (folder / 'metadata.json').write_text(json.dumps(binary_metadata))
            binary = ACTInference(folder, expected_control_mode='servo_counts_binary_gripper')
            proposed = binary.propose(observation)
            np.testing.assert_allclose(proposed[:,:5], actions[:,:5])
            np.testing.assert_array_equal(proposed[:,5], binary.last_raw_action_chunk[:,5]>=.5)
            self.assertTrue(np.isin(proposed[:,5], (0,1)).all())
            with self.assertRaises(ValueError):
                ACTInference(folder, expected_control_mode='servo_counts')

    def test_real_v21_record_train_resume_matches_uninterrupted(self):
        for control_mode in ("cartesian_pose", "servo_counts"):
            with self.subTest(control_mode=control_mode):
                self._real_v21_record_train_resume(control_mode)

    def _real_v21_record_train_resume(self, control_mode):
        import numpy as np
        import torch
        from nexarm_act.dataset import V21Recorder, validate_dataset
        from nexarm_act.train import train
        from nexarm_act.policy import ACTInference
        with tempfile.TemporaryDirectory(prefix="nexarm-act-test-") as directory:
            root = Path(directory)
            data = root / "data"
            # Official AV1 writer requires at least 64x64; model resizes to 32.
            with V21Recorder("local/train_test", data, 10, image_shape=(64, 64, 3),
                             control_mode=control_mode, provenance={"simulation_only": True}) as recorder:
                for episode in range(3):
                    for frame in range(3):
                        state = (np.asarray([2048 + episode + frame, 2048, 2048, 2048, 2048, 2048], dtype=np.float32)
                                 if control_mode == "servo_counts" else
                                 np.asarray([175 + episode + frame * .1, 0, 170, -58, 0, 10], dtype=np.float32))
                        action = state.copy()
                        action[0] += 1 if control_mode == "servo_counts" else .1
                        image = np.full((64, 64, 3), episode * 30 + frame, dtype=np.uint8)
                        recorder.add_frame(state, action, image)
                    recorder.save_episode(success=True)
            self.assertTrue(validate_dataset(data, deep=True)["valid"])
            architecture = {key: value for key, value in self.options.items()
                            if key in {"dim_model", "n_heads", "dim_feedforward", "n_encoder_layers",
                                       "n_decoder_layers", "latent_dim", "n_vae_encoder_layers", "dropout"}}
            config = TrainConfig(str(data), "local/train_test", str(root / "run"),
                                 steps=1, batch_size=1, chunk_size=3, image_size=(32, 32),
                                 cpu_threads=1, eval_every=1, save_every=1, log_every=1,
                                 overfit=control_mode == "servo_counts",
                                 cache_frames=control_mode == "servo_counts",
                                 architecture=architecture)
            first = train(config)
            self.assertEqual(first["steps"], 1)
            inference = ACTInference(root / "run", expected_control_mode=control_mode, cpu_threads=1)
            observation = {STATE_KEY: (np.full(6, 2048, dtype=np.float32) if control_mode == "servo_counts" else
                                       np.asarray([175, 0, 170, -58, 0, 10], dtype=np.float32)),
                           IMAGE_KEY: np.zeros((64, 64, 3), dtype=np.uint8)}
            self.assertEqual(inference.propose(observation).shape, (3, 6))
            train(replace(config, steps=2, resume=str(root / "run")))
            train(replace(config, steps=2, output_dir=str(root / "continuous")))
            resumed = torch.load(root / "run/policy.pt", weights_only=True, map_location="cpu")
            continuous = torch.load(root / "continuous/policy.pt", weights_only=True, map_location="cpu")
            self.assertEqual(resumed["step"], 2)
            self.assertTrue(all(torch.equal(value, continuous["policy"][key])
                                for key, value in resumed["policy"].items()))
            if control_mode == "servo_counts":
                fine = replace(config, init_from=str(root / "run"), output_dir=str(root / "finetune"),
                               learning_rate=5e-6, backbone_learning_rate=5e-6)
                train(fine)
                fine_meta = json.loads((root / "finetune/metadata.json").read_text())
                self.assertTrue(fine_meta["initialization"]["normalization_preserved"])
                self.assertFalse(fine_meta["initialization"]["optimizer_restored"])
                self.assertEqual(json.loads((root / "finetune/normalization.json").read_text()),
                                 json.loads((root / "run/normalization.json").read_text()))
                self.assertEqual(torch.load(root / "finetune/policy.pt", weights_only=True)["step"], 1)
                self.assertEqual(ACTInference(root / "finetune").propose(observation).shape, (3, 6))
                with self.assertRaisesRegex(ValueError, "held-out leakage"):
                    train(replace(fine, overfit=False, output_dir=str(root / "leaky")))


if __name__ == "__main__":
    unittest.main()
