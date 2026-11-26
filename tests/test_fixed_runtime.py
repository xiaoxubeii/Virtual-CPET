"""Batch -> optimizer/checkpoint/selection seam, with real model components."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from virtual_standard_cpet.config import ExperimentConfig, ModelConfig
from virtual_standard_cpet.data import CPETRecords, CPETTensorDataset, NormalizationStats
from virtual_standard_cpet.fixed_selection import prepare_selection, load_selection, evaluate_selection
from virtual_standard_cpet.fixed_training import run_fixed_fit
from virtual_standard_cpet.model import VirtualStandardCPET
from virtual_standard_cpet.uot import SparseTransportPlan
from virtual_standard_cpet.transport_replay import save_transport
from virtual_standard_cpet.fixed_acceptance import accept_training
from virtual_standard_cpet.utils import file_sha256


def worked_data():
    names=["VO2","VCO2","VE","HR","Bf","VT","PetCO2","PetO2","SpO2"]
    random=np.random.default_rng(47)
    n,t,c=8,6,9
    records=CPETRecords(np.asarray([f"test-{i}" for i in range(n)]),
        random.normal(size=(n,t,c)).astype(np.float32),np.ones((n,t,c),bool),
        np.zeros((n,t,1),np.float32),np.tile([0,0,1,1,2,2],(n,1)),np.ones((n,t),bool),
        np.zeros((n,4),np.float32),np.asarray([2]*4+[0]*4),np.asarray([0]*4+[1]*4),
        np.zeros(n),names,["source","reference"])
    stats=NormalizationStats([100.]*c,[1.]*c,0.,1.,[0.]*4,[1.]*4,1.,[1.]*c,channel_names=names)
    return CPETTensorDataset(records,stats)


class FixedRuntimeTest(unittest.TestCase):
    def test_query_only_ode_checkpoint_reduces_saved_activations_without_changing_fit(self):
        torch.set_num_threads(1)
        results = []
        for enabled in (False, True):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                dataset = worked_data()
                cfg = ExperimentConfig()
                cfg.data.channels = dataset.records.channels
                cfg.model = ModelConfig(query_only=True, hidden_dim=16, state_dim=8,
                    condition_dim=8, num_heads=2, encoder_layers=1, flow_layers=1,
                    ff_dim=32, dropout=.1, generator_mode='ode')
                cfg.training.numerical_audit_only = True
                cfg.training.lambda_physics = 0.
                cfg.training.pretrain_epochs = cfg.training.self_flow_epochs = 0
                cfg.training.joint_epochs = 1
                cfg.training.batch_size = cfg.training.ode_aux_batch_size = 2
                cfg.training.ode_every_batches = 1
                cfg.training.ode_steps = cfg.training.fullcurve_selection_steps = 16
                cfg.training.ode_checkpoint = enabled
                cfg.training.amp = False
                cfg.training.cycle_channel_weights = [1.] * 9
                cfg.training.fullcurve_selection_records = 2
                for field in ('lambda_state', 'lambda_cycle', 'lambda_adversarial',
                        'lambda_view', 'lambda_mask', 'lambda_variance',
                        'lambda_uot_alignment', 'lambda_device', 'lambda_disentangle',
                        'lambda_dependence'):
                    setattr(cfg.training, field, 0.)
                teacher = SparseTransportPlan(np.tile(np.arange(4), (4, 1)),
                    np.full((4, 4), .25), np.ones(4), np.full(4, 4.),
                    np.ones(4, bool), 1, 0., 1.)
                save_transport(teacher, 1, root / 'teacher',
                    [f'source::test-{i}' for i in range(4)],
                    [f'reference::test-{i}' for i in range(4, 8)])
                cfg.training.transport_replay_dir = str(root / 'teacher')
                prepare_selection(dataset, cfg, root / 'selection')
                cfg.training.fixed_selection_dir = str(root / 'selection')
                saved_bytes = []

                def save_tensor(tensor):
                    saved_bytes.append(tensor.numel() * tensor.element_size())
                    return tensor

                with torch.autograd.graph.saved_tensors_hooks(save_tensor, lambda tensor: tensor):
                    run_fixed_fit(cfg, dataset, dataset, root / 'run', device=torch.device('cpu'))
                state = torch.load(root / 'run/checkpoints/best.pt', weights_only=False)
                history = json.loads((root / 'run/history.jsonl').read_text().splitlines()[-1])
                results.append((sum(saved_bytes), state['model'], history['loss']))
        self.assertLess(results[1][0], results[0][0] / 2,
            'Configured ODE checkpointing must actually reduce retained activations')
        self.assertAlmostEqual(results[0][2], results[1][2], places=6)
        for name, value in results[0][1].items():
            torch.testing.assert_close(value, results[1][1][name], rtol=1e-5, atol=2e-6)

    def test_query_only_direct_and_ode_replay_teacher_without_source_auxiliary_losses(self):
        torch.set_num_threads(1)
        for architecture in ("direct_tcn","ode"):
            with self.subTest(architecture=architecture), tempfile.TemporaryDirectory() as temp:
                root=Path(temp);dataset=worked_data()
                cfg=ExperimentConfig();cfg.data.channels=dataset.records.channels
                cfg.model=ModelConfig(query_only=True,hidden_dim=16,state_dim=8,condition_dim=8,
                    num_heads=2,encoder_layers=1,flow_layers=1,ff_dim=32,dropout=0.,generator_mode=architecture)
                cfg.training.numerical_audit_only=True;cfg.training.lambda_physics=0.
                cfg.training.pretrain_epochs=cfg.training.self_flow_epochs=0
                cfg.training.joint_epochs=1;cfg.training.batch_size=2;cfg.training.ode_every_batches=1
                cfg.training.ode_aux_batch_size=2;cfg.training.amp=False
                cfg.training.fullcurve_selection_steps=16;cfg.training.cycle_channel_weights=[1.]*9
                for field in ("lambda_state","lambda_cycle","lambda_adversarial","lambda_view","lambda_mask",
                              "lambda_variance","lambda_uot_alignment","lambda_device","lambda_disentangle","lambda_dependence"):
                    setattr(cfg.training,field,0.)
                cfg.training.fullcurve_selection_records=2
                teacher=SparseTransportPlan(np.tile(np.arange(4),(4,1)),np.full((4,4),.25),
                    np.ones(4),np.full(4,4.),np.ones(4,bool),1,0.,1.)
                save_transport(teacher,1,root/"teacher",
                    [f"source::test-{i}" for i in range(4)],
                    [f"reference::test-{i}" for i in range(4,8)])
                cfg.training.transport_replay_dir=str(root/"teacher")
                prepare_selection(dataset,cfg,root/"selection")
                cfg.training.fixed_selection_dir=str(root/"selection")
                report=run_fixed_fit(cfg,dataset,dataset,root/"run",device=torch.device("cpu"))
                self.assertTrue(report["query_only"])
                record=json.loads((root/"run/history.jsonl").read_text().splitlines()[-1])
                self.assertIsNone(record["state"])
                self.assertIsNone(record["cycle"])
                self.assertIsNone(record["physics"])
                self.assertTrue(np.isfinite(record["loss"]))
                checkpoint=torch.load(root/"run/checkpoints/best.pt",weights_only=False)
                self.assertIsNone(checkpoint["ema_encoder"])
                self.assertFalse(any(k.startswith("encoder.") for k in checkpoint["model"]))

    def test_complete_fit_saves_rescorable_epochs_and_both_selection_rules(self):
        torch.set_num_threads(1)
        cfg=ExperimentConfig()
        cfg.model=ModelConfig(hidden_dim=16,state_dim=8,condition_dim=8,num_heads=2,
            encoder_layers=1,flow_layers=1,ff_dim=32,dropout=0.,generator_mode="direct_tcn",
            source_anchor=True)
        cfg.training.numerical_audit_only=True;cfg.training.lambda_physics=0.
        cfg.training.pretrain_epochs=0;cfg.training.self_flow_epochs=0;cfg.training.joint_epochs=2
        cfg.training.batch_size=2;cfg.training.ode_aux_batch_size=2;cfg.training.ode_every_batches=1
        cfg.training.cycle_channel_weights=[1.]*9;cfg.training.fullcurve_selection_steps=16
        cfg.training.amp=False;cfg.training.fullcurve_selection_records=2
        cfg.uot.candidate_topk=4;cfg.uot.endpoint_topk=4;cfg.uot.min_effective_neighbors=1.
        cfg.uot.candidate_mode="fixed_cpet";cfg.uot.marginal_mode="candidate_feasible"
        cfg.uot.plan_update_epochs=1
        dataset=worked_data();cfg.data.channels=dataset.records.channels
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);prepare_selection(dataset,cfg,root/"selection")
            cfg.training.fixed_selection_dir=str(root/"selection")
            report=run_fixed_fit(cfg,dataset,dataset,root/"run",device=torch.device("cpu"))
            self.assertEqual(report["completed_joint_epochs"],2)
            self.assertEqual(report["status"],"training_complete_pending_evaluation")
            self.assertEqual(report["selection_policy"]["generator_weights"],"live_model")
            history=[json.loads(x) for x in (root/"run/history.jsonl").read_text().splitlines()]
            joint=[x for x in history if x["stage"]=="uot_flow_joint"]
            self.assertEqual(len(joint),2)
            for index,record in enumerate(joint):
                self.assertIsNone(record["physics"])
                checkpoint=torch.load(root/"run/checkpoints"/f"joint_epoch_{index+1:03d}.pt",weights_only=False)
                for key in ("optimizer","ema_encoder","rng","grad_scaler","selection","model"):
                    self.assertIn(key,checkpoint)
                model=VirtualStandardCPET(cfg.model,9)
                model.load_state_dict(checkpoint["model"])
                rescored=evaluate_selection(model,load_selection(root/"selection",dataset),torch.device("cpu"),cfg,dataset.stats)
                self.assertAlmostEqual(rescored["primary"],record["validation_selection_score"],places=6)
            self.assertTrue((root/"run/checkpoints/best.pt").exists())
            self.assertTrue((root/"run/checkpoints/best_reference_only.pt").exists())
            self.assertFalse((root/"run/ACCEPTED.json").exists())
            accepted=accept_training(root/"run",validation=dataset,device=torch.device("cpu"))
            self.assertEqual(accepted["status"],"training_accepted_pending_evaluation")
            self.assertEqual(accepted["rescore_rules"],["primary","reference_only"])
            execution_code = root / 'run/private/execution_code/train.py'
            execution_code.parent.mkdir(parents=True, exist_ok=True)
            execution_code.write_text('# test-only execution evidence\n')
            execution = root / 'run/EXECUTION_CODE_PATCH.json'
            execution.write_text(json.dumps({'files': {
                'private/execution_code/train.py': file_sha256(execution_code)}}))
            rebound = accept_training(root / 'run', validation=dataset, device=torch.device('cpu'))
            self.assertIn('EXECUTION_CODE_PATCH.json', rebound['files'])
            self.assertIn('private/execution_code/train.py', rebound['files'])
            execution_code.write_text('# altered execution evidence\n')
            with self.assertRaisesRegex(ValueError, 'Execution code'):
                accept_training(root / 'run', validation=dataset, device=torch.device('cpu'))
            altered=joint[-1];altered["validation_selection_score"]=-1.
            with (root/"run/history.jsonl").open("a") as stream:stream.write(json.dumps(altered)+"\n")
            with self.assertRaises(ValueError):
                accept_training(root/"run",validation=dataset,device=torch.device("cpu"))


if __name__=="__main__":
    unittest.main()
