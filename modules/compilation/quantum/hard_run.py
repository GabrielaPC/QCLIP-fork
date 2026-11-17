import math, time, torch, mlflow, tempfile, pickle, os, io, yaml, requests
import numpy as np
from pathlib import Path
from tqdm import tqdm
from itertools import batched

from qiskit import transpile, QuantumCircuit, qpy
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel
from qiskit_ibm_runtime.fake_provider import FakeMiami  
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2 as Sampler
from qiskit.transpiler import CouplingMap, PassManager, InstructionDurations
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling
from qiskit.circuit.library import XGate, YGate

from qiskit_ionq import IonQProvider, ErrorMitigation
from qiskit_ionq import GPIGate

from iqm.qiskit_iqm import IQMProvider
from iqm.iqm_client import CircuitCompilationOptions, DDMode, DDStrategy
from iqm.qubit_selector.qubit_selector import CostEvaluator
from iqm.qubit_selector.qiskit_utils import perform_backend_transpilation


from modules.utils.tensor_ops import einsum2interleaved
from modules.utils.quantum_ops import tn2qiskit, tn2params
from modules.utils.general import gen_id, store_pkl


# Modified versions of the classes in emul.py adapted to hardware execution.
class ProviderBackendManager:
    def __init__(self, config, qlimit=None):
        self.config = config
        self.amplitude_encode = True if config['vision']['method'] == 'amp' else False
        self.discard = self.config.get('discard', False)
        self.out_q = self.config.get('embedding_qubits', None) if self.discard else None
        self.meas_method = self.config.get('emulate', {}).get('measurement_method', 'compute_uncompute')
        self.qlimit = qlimit
        self._backend = None
        self.coupling_map = None
        self.basis_gates = None
        self.dd = self.config.get('qem', {}).get('dd', False)
        self._setup_backend()

    def _setup_backend(self):
        pass

    @property
    def backend(self):
        return self._backend

    @property
    def get_physical_circuit(self):
        return self.basis_gates, self.coupling_map

    def transpile(self, template_dict, optimization_level=1):
        
        for info_dict in template_dict.values():
            info_dict["template"] = transpile(
                info_dict["template"], 
                target=self._backend.target,
                optimization_level=optimization_level,
                num_processes=4  # Kept strict to manage RAM limits
            )

        return template_dict
    
    def compile_circuits(self, dataset, text_model, image_model, limit=None, opt_lvl=1):
        data_size = min(limit, len(dataset)) if limit else len(dataset)
        print(f" Compiling {data_size} circuit pairs from dataset with {len(dataset)} samples.")

        txt_params = text_model._get_params()
        img_params = image_model._get_params()             

        failed_circuits = 0

        templates_dict_pos ={}
        templates_dict_neg ={}

        for idx in tqdm(range(data_size), desc="Compiling Qiskit DAGs", unit="pair"):
            try:
                sample = dataset[idx]
                image = sample["image"]
                pos_einsum, pos_wires = sample["pos_caption"]
                neg_einsum, neg_wires = sample["neg_caption"]


                if templates_dict_pos.get(pos_einsum, None):
                    pos_txt_p = tn2params(pos_wires, txt_params)
                    pos_txt_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in pos_txt_p.items()}


                    img_vars = img_params | image_model.encode_features(image)
                    img_p = tn2params(image_model.gate_arr, img_vars, img=True)
                    img_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in img_p.items()}
                    pos_txt_p.update(img_p)

                    templates_dict_pos[pos_einsum]["params"].append(pos_txt_p)
                    templates_dict_pos[pos_einsum]["og_pos"].append(idx)

                else:

                    qc_pos_txt, pos_out_q, pos_txt_p = tn2qiskit(
                        einsum2interleaved(pos_einsum), pos_wires, txt_params, out_q=self.out_q, meas_output=False
                    )

                    if qc_pos_txt.num_qubits > self.qlimit:
                        failed_circuits += 1
                        continue

                    img_vars = img_params | image_model.encode_features(image)
                    in_idx, out_idx = einsum2interleaved(image_model.einsum_expr.replace('b', ''))
                    qc_img, _, img_p = tn2qiskit([in_idx, out_idx], image_model.gate_arr, img_vars, out_q=self.out_q, meas_output=False, img=True)

                    pos_txt_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in pos_txt_p.items()}
                    img_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in img_p.items()}
                    pos_txt_p.update(img_p)
                    # Assemble frames
                    if self.meas_method == 'compute_uncompute':
                        qc_pos = self._compute_uncompute(qc_pos_txt, qc_img, pos_out_q)
                    elif self.meas_method == 'destructive_swap':
                        qc_pos = self._destructive_swap(qc_pos_txt, qc_img, pos_out_q)
    
                    qc_pos.metadata = {"output_qubits": pos_out_q, "2q_gates_raw": qc_pos.num_nonlocal_gates(), "einsum": pos_einsum, "pos":True}

                    templates_dict_pos[pos_einsum] = {
                        "template" : qc_pos,
                        "params" : [pos_txt_p],
                        "og_pos" : [idx],
                        "pos": True
                    }


                if templates_dict_neg.get(neg_einsum, None):
                    neg_txt_p = tn2params(neg_wires, txt_params)
                    neg_txt_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in neg_txt_p.items()}

                    img_vars = img_params | image_model.encode_features(image)
                    img_p = tn2params(image_model.gate_arr, img_vars, img=True)
                    img_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in img_p.items()}
                    neg_txt_p.update(img_p)
                    templates_dict_neg[neg_einsum]["params"].append(neg_txt_p)
                    templates_dict_neg[neg_einsum]["og_pos"].append(idx)

                else:

                    if templates_dict_pos.get(neg_einsum, None): # sharing the same template when matching einsum
                        neg_txt_p = tn2params(neg_wires, txt_params)
                        neg_txt_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in neg_txt_p.items()}
    
                        img_vars = img_params | image_model.encode_features(image)
                        img_p = tn2params(image_model.gate_arr, img_vars, img=True)
                        img_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in img_p.items()}
                        neg_txt_p.update(img_p)

                        qc_neg = templates_dict_pos[neg_einsum]["template"].copy()
                        qc_neg.metadata["pos"] = False

                        templates_dict_neg[neg_einsum] = {
                            "template" : qc_neg,
                            "params" : [neg_txt_p],
                            "og_pos" : [idx],
                            "pos": False
                        }
                    else:

                        qc_neg_txt, neg_out_q, neg_txt_p = tn2qiskit(
                            einsum2interleaved(neg_einsum), neg_wires, txt_params, out_q=self.out_q, meas_output=False
                        )

                        if qc_neg_txt.num_qubits > self.qlimit:
                            failed_circuits += 1
                            templates_dict_pos[pos_einsum]["params"].pop(-1)
                            templates_dict_pos[pos_einsum]["og_pos"].pop(-1)
                            continue

                        img_vars = img_params | image_model.encode_features(image)
                        in_idx, out_idx = einsum2interleaved(image_model.einsum_expr.replace('b', ''))
                        qc_img, _, img_p = tn2qiskit([in_idx, out_idx], image_model.gate_arr, img_vars, out_q=self.out_q, meas_output=False, img=True)

                        neg_txt_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in neg_txt_p.items()}
                        img_p = {k: float(v.item()) if hasattr(v, 'item') else float(v) for k, v in img_p.items()}
                        neg_txt_p.update(img_p)
                        # Assemble frames
                        if self.meas_method == 'compute_uncompute':
                            qc_neg = self._compute_uncompute(qc_neg_txt, qc_img, neg_out_q)
                        elif self.meas_method == 'destructive_swap':
                            qc_neg = self._destructive_swap(qc_neg_txt, qc_img, neg_out_q)
        
                        qc_neg.metadata = {"output_qubits": neg_out_q, "2q_gates_raw": qc_neg.num_nonlocal_gates(), "einsum": neg_einsum, "pos": False}

                        templates_dict_neg[neg_einsum] = {
                            "template" : qc_neg,
                            "params" : [neg_txt_p],
                            "og_pos" : [idx],
                            "pos": False
                        }

            except Exception as e:
                if isinstance(e, KeyError):
                    print(f"\n[DEBUG] KeyError on index {idx}. Available keys in sample: {list(sample.keys())}")
                print(f" Error compiling circuit pair at index {idx}: {e}")
                failed_circuits += 1
        
        print(f" Compiled {data_size} circuit pairs | Dropped {failed_circuits} samples.")
        pos_templates = self.transpile(templates_dict_pos, optimization_level=opt_lvl)
        neg_templates = self.transpile(templates_dict_neg, optimization_level=opt_lvl)

        return pos_templates, neg_templates
    def _strip_clbits(self, qc):
        if qc.num_clbits == 0:
            return qc
        clean_qc = QuantumCircuit(qc.num_qubits)
        for instr in qc.data:
            if instr.operation.name != 'measure':
                qargs = [qc.find_bit(q).index for q in instr.qubits]
                clean_qc.append(instr.operation, qargs)
        return clean_qc

    def _compute_uncompute(self, qc_txt, qc_img, out_q):
        qc_txt = self._strip_clbits(qc_txt)
        qc_img = self._strip_clbits(qc_img)

        n_txt = qc_txt.num_qubits
        n_out = len(out_q)

        if self.discard:
            qc = QuantumCircuit(n_txt, n_out)
            qc.compose(qc_txt, inplace=True)
            qc.compose(qc_img.inverse(), qubits=out_q, inplace=True)
            qc.measure(out_q, range(n_out))
        else:
            qc = QuantumCircuit(n_txt, n_txt)
            qc.compose(qc_txt, inplace=True)
            qc.compose(qc_img.inverse(), qubits=out_q, inplace=True)
            qc.measure(range(n_txt), range(n_txt))
        return qc
    
    def _destructive_swap(self, qc_txt, qc_img, out_q):
        qc_txt = self._strip_clbits(qc_txt)
        qc_img = self._strip_clbits(qc_img)

        n_out = len(out_q)
        n_txt = qc_txt.num_qubits
        n_total = n_txt + n_out

        if self.discard:
            qc = QuantumCircuit(n_total, 2 * n_out)
            qc.compose(qc_txt, range(n_txt), inplace=True)
            qc.compose(qc_img, range(n_txt, n_total), inplace=True)

            for i, q_out in enumerate(out_q):
                img_q = n_txt + i 
                qc.cx(q_out, img_q)
                qc.h(q_out)
                qc.measure(q_out, i)
                qc.measure(img_q, n_out + i)
        else:
            qc = QuantumCircuit(n_total, n_total)
            qc.compose(qc_txt, range(n_txt), inplace=True)
            qc.compose(qc_img, range(n_txt, n_total), inplace=True)

            for i, q_out in enumerate(out_q):
                img_q = n_txt + i 
                qc.cx(q_out, img_q)
                qc.h(q_out)
            qc.measure(range(n_total), range(n_total))
        return qc

class IonQBackendManager(ProviderBackendManager):
    def __init__(self, config, qlimit=None):
        super().__init__(config, qlimit)

    def _setup_backend(self):
        provider = IonQProvider(self.config.get('env_vars').get('ionq_token')) # TODO: update to safer option

        # self.backend_name = "qpu.forte-enterprise-1"
        self.backend_name = "qpu.forte-1"

        if self.config.get('ionq').get("mode") in ["estimation", "execution"]:
            self._backend = provider.get_backend(self.backend_name)
        else:
            self._backend = provider.get_backend("simulator")
            if self.config.get('ionq').get("noisy_simulation", False):
                self._backend.set_options(noise_model="forte-enterprise-1")

        self.coupling_map = self._backend.coupling_map
        self.basis_gates = self._backend.basis_gates
    

    def transpile(self, circuits, batch_size=128, optimization_level=1):
            transpiled_circs = []
            chunks = [circuits[i:i + batch_size] for i in range(0, len(circuits), batch_size)]

            if self.dd:
                # Standard published physical parameters for IonQ hardware:
                durations = InstructionDurations(
                    [
                        ("rz", None, 0),             # Zero duration for virtual Z
                        ("gpi", None, 15_000),       # 15 us as int
                        ("gpi2", None, 15_000),
                        ("rx", None, 15_000),
                        ("ry", None, 15_000),
                        ("x", None, 15_000),
                        ("y", None, 15_000),
                        ("h", None, 15_000),
                        ("ms", None, 350_000),       # 350 us as int
                        ("cx", None, 350_000),
                        ("zz", None, 350_000),
                        ("crz", None, 350_000),
                        ("measure", None, 50_000),   # 50 us as int
                    ],
                    dt=1e-9  # dt = 1 nanosecond (tells Qiskit that each integer unit is 1 ns)
                )
                dd_sequence = [XGate(), YGate(), XGate(), YGate()]

                # dd_sequence = [GPIGate(0), GPIGate(0.25), GPIGate(0), GPIGate(0.25)] # XYXY sequence translated to IonQ native gates

            
            for chunk in tqdm(chunks, desc="Transpiling", unit="batch"):
                transpiled_chunk = transpile(
                    chunk,
                    target=self._backend.target,
                    optimization_level=1,
                    num_processes=4  # Kept strict to manage RAM limits
                )

                if self.dd:
                    # transpiled_chunk[0].draw("mpl", filename="og_circuit.jpeg", fold=-1)
                    
                    # 4. Build the DD PassManager
                    # - ALAP (As-Late-As-Possible) calculates idle gaps
                    # - PadDynamicalDecoupling inserts the sequence into those gaps
                    pm = PassManager([
                        ALAPScheduleAnalysis(durations),
                        PadDynamicalDecoupling(durations, dd_sequence)
                    ])

                    transpiled_chunk = pm.run(transpiled_chunk)
                    for c in transpiled_chunk: c.data = [inst for inst in c.data if getattr(inst, "operation", inst[0]).name != "delay"] # Removing delays

                    # transpiled_chunk[0].draw("mpl", filename="dd_circuit.jpeg", fold=-1)


                transpiled_circs.extend(transpiled_chunk)

            # self._backend.options.dynamical_decoupling.enable = True
            return transpiled_circs

class IQMBackendManager(ProviderBackendManager):
    def __init__(self, config, qlimit=None):
        super().__init__(config, qlimit)

    def _setup_backend(self):
        os.environ["IQM_TOKEN"] = self.config.get('env_vars').get('iqm_token')

        iqm_server = "https://resonance.iqm.tech/" 
        backend_name = "emerald"

        provider = IQMProvider(iqm_server, quantum_computer = backend_name)
        self._backend = provider.get_backend()

        self.coupling_map = self._backend.coupling_map
        self.basis_gates = self._backend.operation_names

    def transpile(self, circuits, batch_size=128, optimization_level=1):
        transpiled_circs = []
        # chunks = [circuits[i:i + batch_size] for i in range(0, len(circuits), batch_size)]

        for circuit in circuits:
            layouts, _ = CostEvaluator(backend=self._backend, quantum_circuit=circuit).get_top_layouts(num_layouts=1)

            transp_circuit = perform_backend_transpilation([circuit],
                                                            self._backend,
                                                            layouts[0],
                                                            self.coupling_map.reduce(mapping=layouts[0]),
                                                            qiskit_optim_level = optimization_level
                                                            )
            transpiled_circs.append(transp_circuit)
        
        # for chunk in tqdm(chunks, desc="Transpiling", unit="batch"):
        #     transpiled_chunk = transpile(
        #         chunk, 
        #         target=self._backend.target,
        #         optimization_level=optimization_level,
        #         # layout_method='trivial',
        #         # seed_transpiler=42,
        #         num_processes=4  # Kept strict to manage RAM limits
        #     )
        #     transpiled_circs.extend(transpiled_chunk)
        return transpiled_circs
    
class IBMBackendManager(ProviderBackendManager):
    def __init__(self, config, qlimit=None):
        super().__init__(config, qlimit)

    def _setup_backend(self):
        QiskitRuntimeService.save_account(token=self.config.get('env_vars').get('ibm_token'), instance=self.config.get('env_vars').get('ibm_instance'), overwrite=True, set_as_default=True)
        service = QiskitRuntimeService()
        # self._backend = service.backend("ibm_miami")
        self._backend = service.backend("ibm_kingston")
        self.coupling_map = self._backend.coupling_map
        self.basis_gates = self._backend.basis_gates
        self.basis_gates.remove('xslow')
        
class ProviderManager:
    def __init__(self, config, backend, job_info=None):
        self.config = config
        self.backend = backend
        self.shots = self.config.get('emulate', {}).get('shots', 0)
        if job_info is not None:
            self.discard = job_info.get('discard', False)
            self.meas_method = job_info.get('measurement_method', 'compute_uncompute')
        else:
            self.discard = self.config.get('discard', False)
            self.meas_method = self.config.get('emulate', {}).get('measurement_method', 'compute_uncompute')
        self.dataset_name = config['dataset']['name']
        self.experiment_name = gen_id(config)
        self.sampler = Sampler(self.backend)
        self.fcqem = self.config.get('qem', {}).get('fcqem', False)

    def shot_estimation(self, nq_out, nq_ps=0, resolution=50):
        raw_shots = resolution * max(nq_ps, 1) * (2 ** nq_out)
        self.shots = min(int(math.ceil(raw_shots)), 100_000)

    def submit_job(self, templates_dict_array, shots=None):
        if shots == None:
            shots = self.shots

        if self.config["qem"].get("dd", False):
            self.sampler.options.dynamical_decoupling.enable = True
            self.sampler.options.dynamical_decoupling.sequence_type = "XY4"

        circ_param_tuples = []

        templates_dict_pos, templates_dict_neg = templates_dict_array
        for info_dict in templates_dict_pos.values():
            qc = info_dict["template"]
            names = [p.name for p in qc.parameters]
            params_array = np.array([[{k.name: v for k, v in d.items()}[n] for n in names] for d in info_dict["params"]], dtype=float)

            circ_param_tuples.append((qc,params_array))

        for info_dict in templates_dict_neg.values():
            qc = info_dict["template"]
            names = [p.name for p in qc.parameters]
            params_array = np.array([[{k.name: v for k, v in d.items()}[n] for n in names] for d in info_dict["params"]], dtype=float)

            circ_param_tuples.append((qc,params_array))

        result = self.sampler.run(circ_param_tuples, shots=shots)
        job_id = result.job_id()
        # job_id = ""

        self._save_job(templates_dict_array, shots, job_id)

    def _save_job(self, templates_dict_array, shots, job_id):

        templates_dict_pos, templates_dict_neg = templates_dict_array

        for info_dict in templates_dict_pos.values():
            qc_file = io.BytesIO()
        
            qpy.dump(info_dict["template"], qc_file)
            info_dict["template"] = qc_file.getvalue()
            info_dict["params"] = [{k.name: float(v) for k, v in d.items()} for d in info_dict["params"]]

        for info_dict in templates_dict_neg.values():
                    qc_file = io.BytesIO()
                
                    qpy.dump(info_dict["template"], qc_file)
                    info_dict["template"] = qc_file.getvalue()
                    info_dict["params"] = [{k.name: float(v) for k, v in d.items()} for d in info_dict["params"]]

        job_info = {
            "backend": self.config["backend"],
            "job_id": job_id,
            "shots": shots,
            "text": self.config["text"],
            "vision": self.config["vision"],
            "dataset": self.config["dataset"]["name"],
            "emulation_set": self.config["emulate"]["set"],
            "measurement_method": self.config["emulate"]["measurement_method"],
            "discard": self.config.get("discard", False),
            "qc_templates_pos": templates_dict_pos,
            "qc_templates_neg": templates_dict_neg,
        }

        save_filename = f"{self.config["backend"]}__{gen_id(self.config)}"
        print(f"Saved job information to {save_filename}")
        with open(f"jobs/{save_filename}.yaml", "w") as file:
            yaml.dump(job_info, file)

    def _get_results(self, job_id):
        job = self.backend.retrieve_job(job_id)
        return job.result().get_counts()

    def _get_counts(self, results, idx):
        return results[idx]

    def _fcqem(self, counts):
        total_shots = sum(counts.values())

        new_counts = counts.copy()
        probs_sum = 0
        for str, prob in new_counts.items():
            new_prob = (prob/total_shots)**2
            new_counts[str] = new_prob
            probs_sum += new_prob
        for str, prob in new_counts.items():
            new_counts[str] = round((prob/probs_sum)*total_shots)

        return new_counts
        
    def retrieve_job(self, job_info):
        qc_bin = io.BytesIO(job_info["qc_array"])
        qc_array = qpy.load(qc_bin)

        num_jobs = len(qc_array)

        pos_result_tensor = []
        neg_result_tensor = []
        
        results = self._get_results(job_info["job_id"])

        for idx in tqdm(range(num_jobs), desc="Retrieving jobs", unit="job"):

            counts = self._get_counts(results, idx)

            qc = qc_array[idx]
            if self.meas_method == "compute_uncompute":
                fidelity = self._eval_compute_uncompute(qc, counts)
            elif self.meas_method == "destructive_swap":
                fidelity = self._eval_destructive_swap(qc, counts)
            else:
                raise ValueError(f"Unknown measurement method: {self.meas_method}")
            
            if idx%2 == 0:
                pos_result_tensor.append(fidelity)
            else:
                neg_result_tensor.append(fidelity)

        pos_result_tensor = torch.tensor(pos_result_tensor)    
        neg_result_tensor = torch.tensor(neg_result_tensor)

        pos_f = torch.full(pos_result_tensor.size(), torch.pi / 2) - torch.acos(pos_result_tensor.abs().clamp(0, 1))
        neg_f = torch.full(neg_result_tensor.size(), torch.pi / 2) - torch.acos(neg_result_tensor.abs().clamp(0, 1))

        return pos_f, neg_f   

    def _eval_compute_uncompute(self, qc, counts):
        total_shots = sum(counts.values())
        if total_shots == 0:
            return 0.0

        if self.fcqem:
            counts = self._fcqem(counts)        

        out_qs = set(qc.metadata.get("output_qubits", []))
        num_clbits = qc.num_clbits

        if self.discard:
            print("hey")
            target_str = "0" * num_clbits
            return counts.get(target_str, 0) / total_shots
        else:
            accepted_shots = 0
            all_zero_shots = counts.get("0" * num_clbits, 0)
            for bstr, count in counts.items():
                rev_bstr = bstr[::-1]  
                if all(rev_bstr[q] == '0' for q in range(num_clbits) if q not in out_qs):
                    accepted_shots += count
            if accepted_shots == 0:
                return 0.0
            return all_zero_shots / accepted_shots
        
    def _eval_destructive_swap(self, qc, counts):
        out_qs = qc.metadata.get("output_qubits", [])
        n_out = len(out_qs)

        accepted_shots = 0
        weighted_parity_sum = 0

        if self.fcqem:
            counts = self._fcqem(counts)    


        if self.discard:
            for bstr, count in counts.items():
                rev_bstr = bstr[::-1]
                k = sum(
                    int(rev_bstr[i]) * int(rev_bstr[n_out + i]) 
                    for i in range(n_out)
                )
                parity_sign = 1 if k % 2 == 0 else -1
                weighted_parity_sum += count * parity_sign
                accepted_shots += count
        else:
            n_txt = qc.num_clbits - n_out
            aux_qs = [q for q in range(n_txt) if q not in out_qs]

            for bstr, count in counts.items():
                rev_bstr = bstr[::-1]
                if all(rev_bstr[q] == '0' for q in aux_qs):
                    k = sum(
                        int(rev_bstr[out_qs[i]]) * int(rev_bstr[n_txt + i])
                        for i in range(n_out)
                    )
                    parity_sign = 1 if k % 2 == 0 else -1
                    weighted_parity_sum += count * parity_sign
                    accepted_shots += count
        if accepted_shots == 0:
            return 0.0

        fidelity = weighted_parity_sum / accepted_shots
        return max(0.0, float(fidelity))

    def log_experiment(self, data, exec_time, einsum_data):
        mlf_db_path = Path.cwd() / f"mlf_dbs/{self.dataset_name}.db"
        mlf_db_path.parent.mkdir(parents=True, exist_ok=True)
        mlflow.pytorch.autolog(log_models=False)
        mlflow.set_tracking_uri(f"sqlite:///{mlf_db_path}")
        mlflow.set_experiment(self.dataset_name+'emul')

        meas_method = self.config.get('emulate', {}).get('measurement_method', 'compute_uncompute')
        with mlflow.start_run(run_name=f"{self.experiment_name}"):
            mlflow.log_params({
                "dataset": self.dataset_name,
                "measurement_method": meas_method,
                "embedding_qubits": self.config.get('embedding_qubits', 0),
                "discard_qubits": self.config.get('discard', False),
                "epsilon": self.config.get('emulate', {}).get('eps', 0.01),
                "shots": self.shots,
                "backend_method": self.config.get('emulate', {}).get('backend', 'statevector'),
                "noise_enabled": self.config.get("noise", False), 
                "vision_method": self.config.get('vision', {}).get('method'),
            })

            if einsum_data:
                max_dict = {'max_qubits': einsum_data['max'][0], 
                            'max_gates': einsum_data['max'][1], 
                            'max_depth': einsum_data['max'][2], 
                            'max_intermediate_state': einsum_data['max'][3], 
                            'max_2q_gates': einsum_data['max'][4]}
                mlflow.log_metrics(max_dict)
                avg_dict = {'avg_qubits': einsum_data['avg'][0], 
                            'avg_gates': einsum_data['avg'][1], 
                            'avg_depth': einsum_data['avg'][2], 
                            'avg_intermediate_state': einsum_data['avg'][3], 
                            'avg_2q_gates': einsum_data['avg'][4]}
                mlflow.log_metrics(avg_dict)
            
            mlflow.log_metrics({'execution_time': exec_time, 'accuracy': data['accuracy']})
            with tempfile.TemporaryDirectory() as tmp_dir:
                raw_pkl_path = Path(tmp_dir) / "raw_data.pkl"
                with open(raw_pkl_path, "wb") as f:
                    pickle.dump(data, f)
                mlflow.log_artifact(str(raw_pkl_path), artifact_path="raw_outputs")
        print(f" Logged run metrics & artifacts to: {mlf_db_path}")

    def get_job_circuits(self, job_info):
        qc_bin = io.BytesIO(job_info["qc_array"])
        qc_array = qpy.load(qc_bin)
        return [qc_array[i] for i in range(0,len(qc_array),2)] # Only returning positive circuits, may change for ARO

    def run_experiment(self, job_info, save_margins=True):
        torch.cuda.empty_cache()

        all_pos_fidelities = []
        all_neg_fidelities = []

        pos_raw, neg_raw = self.retrieve_job(job_info)

        correct = (pos_raw > neg_raw).float()
        accuracy = correct.mean().item()


        all_pos_fidelities.append(pos_raw.mean().item())
        all_neg_fidelities.append(neg_raw.mean().item())

        print(f" Trial | Accuracy: {accuracy * 100:.2f}% | Mean Pos Fid: {pos_raw.mean().item():.4f} | Mean Neg Fid: {neg_raw.mean().item():.4f}")

        pos_fids = np.array(all_pos_fidelities)
        neg_fids = np.array(all_neg_fidelities)


        pos_mean = float(np.mean(pos_fids))
        pos_std = float(np.std(pos_fids, ddof=1)) 
        neg_mean = float(np.mean(neg_fids))
        neg_std = float(np.std(neg_fids, ddof=1)) 

        # if self.discard:
        #     all_raw = torch.cat([pos_raw, neg_raw])
        #     f_min, f_max = all_raw.min(), all_raw.max()
        #     if f_max - f_min >= 1e-6:
        #         pos_raw = (pos_raw - f_min) / (f_max - f_min)
        #         neg_raw = (neg_raw - f_min) / (f_max - f_min)
        # pos_f = torch.asin((0.5 + 0.5 * pos_raw).abs().clamp(0, 1))
        # neg_f = torch.asin((0.5 + 0.5 * neg_raw).abs().clamp(0, 1))

        if save_margins:
            pos_circs = self.get_job_circuits(job_info)

            margins = {
                "pos_score": np.array(pos_raw),
                "neg_score": np.array(neg_raw),
                "margin": pos_raw - neg_raw,
                "2q_gates": np.array([qc.num_nonlocal_gates() for qc in pos_circs]),
                # "2q_gates_raw": np.array([qc.metadata["2q_gates_raw"] for qc in pos_circs]),
                # "num_qubits": np.array([len(qc.layout.initial_index_layout(filter_ancillas=True)) for qc in pos_circs]),
                "num_qubits": np.array([qc.num_qubits for qc in pos_circs]),
                "provider": self.config["backend"],
                "measurement_method": job_info.get('measurement_method', 'compute_uncompute'),
                "discard": job_info['discard']
            }            


            from random import randint
            save_filename = f"margins/{job_info["backend"]}__{job_info.get('measurement_method', 'compute_uncompute')}__{'disc' if job_info['discard'] else 'post'}_{gen_id(self.config)}_{randint(100,999)}.pkl"
            print(f"Saved job results to {save_filename}")
            store_pkl(margins, save_filename)


        return {
            "accuracy": accuracy,
            "pos_fidelity_mean": pos_mean,
            "pos_fidelity_std": pos_std,
            "neg_fidelity_mean": neg_mean,
            "neg_fidelity_std": neg_std,
        }

class IonQProviderManager(ProviderManager):
    def __init__(self, config, backend, job_info=None):
        super().__init__(config, backend, job_info)

    def _get_results(self, job_id):
        job = self.backend.retrieve_job(job_id)
        print(job.compiled_circuit())
        return job.result().get_counts()
    
    def _get_counts(self, results, idx):
        return results[idx]

    def submit_job(self, qc_array, shots=None):
        if shots == None:
            shots = self.shots
        
        if self.config.get('ionq').get("mode") == "estimation":
            result = self.backend.run(qc_array, shots = shots, dry_run = True, error_mitigation=ErrorMitigation.NO_DEBIASING)
        else:
            result = self.backend.run(qc_array, shots = shots, error_mitigation=ErrorMitigation.NO_DEBIASING)

        job_id = result.job_id()

        self._save_job(qc_array, shots, job_id)

class IQMProviderManager(ProviderManager):
    def __init__(self, config, backend, job_info=None):
        super().__init__(config, backend, job_info)

    def _get_results(self, job_id):
        results = []
        for slice_id in job_id:
            job = self.backend.retrieve_job(slice_id)
            results = results + job.result().get_counts()
        return results

    def submit_job(self, qc_array, shots=None):
        if shots == None:
            shots = self.shots

        qc_arrays = batched(qc_array, 100)
        job_ids = []
        for qc_slice in qc_arrays:
            result = self.backend.run(qc_slice, shots=shots, circuit_compilation_options = CircuitCompilationOptions(dd_mode=DDMode.ENABLED))
            job_ids.append(result.job_id())

        self._save_job(qc_array, shots, job_ids)

class IBMProviderManager(ProviderManager):
    def __init__(self, config, backend, job_info=None):
        super().__init__(config, backend, job_info) 
        QiskitRuntimeService.save_account(token=self.config.get('env_vars').get('ibm_token'), instance=self.config.get('env_vars').get('ibm_instance'), overwrite=True, set_as_default=True)
        self.service = QiskitRuntimeService()

    def _get_results(self, job_id):
        job = self.service.job(job_id)
        return job.result()

    def get_job_circuits(self, job_info):
        templates_dict_pos = job_info["qc_templates_pos"]
        pos_circs = []

        return [info_dict["template"][0] for info_dict in templates_dict_pos.values()] # Only saving the qc of each template once, maybe need to do something more complex in the future


    def retrieve_job(self, job_info):
        templates_dict_pos = job_info["qc_templates_pos"]
        templates_dict_neg = job_info["qc_templates_neg"]

        for info_dict in templates_dict_pos.values():
            qc_bin = io.BytesIO(info_dict["template"])
            info_dict["template"] = qpy.load(qc_bin)

        for info_dict in templates_dict_neg.values():
                qc_bin = io.BytesIO(info_dict["template"])
                info_dict["template"] = qpy.load(qc_bin)

        num_jobs = sum(len(info["og_pos"]) for info in templates_dict_pos.values())

        pos_result_tensor = [None] * num_jobs
        neg_result_tensor = [None] * num_jobs
        
        results = self._get_results(job_info["job_id"])
        for result in results:
            if result.metadata["circuit_metadata"]["pos"]:
                info_dict = templates_dict_pos[result.metadata["circuit_metadata"]["einsum"]]
            else:
                info_dict = templates_dict_neg[result.metadata["circuit_metadata"]["einsum"]]

            all_counts = result.join_data()
            qc = info_dict["template"][0]


            for idx in range(len(info_dict["og_pos"])):
                counts = self._get_counts(all_counts, idx)

                if self.meas_method == "compute_uncompute":
                    fidelity = self._eval_compute_uncompute(qc, counts)
                elif self.meas_method == "destructive_swap":
                    fidelity = self._eval_destructive_swap(qc, counts)
                else:
                    raise ValueError(f"Unknown measurement method: {self.meas_method}")


            
                if info_dict["pos"]:
                    pos_result_tensor[info_dict["og_pos"][idx]] = fidelity
                else:
                    neg_result_tensor[info_dict["og_pos"][idx]] = fidelity


        pos_result_tensor = torch.tensor(pos_result_tensor)    
        neg_result_tensor = torch.tensor(neg_result_tensor)

        pos_f = torch.full(pos_result_tensor.size(), torch.pi / 2) - torch.acos(pos_result_tensor.abs().clamp(0, 1))
        neg_f = torch.full(neg_result_tensor.size(), torch.pi / 2) - torch.acos(neg_result_tensor.abs().clamp(0, 1))

        return pos_f, neg_f   
    
    def _get_counts(self, results, idx):
        return results.get_counts(idx)
