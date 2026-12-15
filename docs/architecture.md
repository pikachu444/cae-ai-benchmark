# Architecture

The CLI selects a command before importing its backend. Building a mesh, checking native diagnostics and reading a training frame do not launch a solver.

```mermaid
flowchart LR
  Plan[Sampling / CSV] --> Scheduler[Batch scheduler]
  Scheduler --> Worker[Run pipeline]
  Worker --> Example[Example registry]
  Example --> Mesh[Mesh + materials]
  Mesh --> Writer[Keyword + JSON]
  Writer --> Adapter[OpenCourant]
  Adapter --> Gate[QC + history]
  Gate -->|pass| Store[Convert and verify]
  Gate -->|reject| Failure[Failure CSV]
  Store --> Marker[.verified]
  Marker --> Index[index.csv]
  Adapter --> Viz[Pilot inspection and plots]
```

`batch` owns concurrency, ETA and coordinator writes. `pipeline` handles resource waits, retry, cleanup and publishing. `solvers` owns subprocess arguments and discovery. `pilot.check_output` checks the shell mapping and exports history. `qc.check` returns a `QCResult`; `evaluate` preserves flat diagnostics. See [retention and rule versions](../sims/BATCH.md).

```mermaid
flowchart LR
  Config[Defaults + profile + CLI] --> Regime[Regime and subset]
  Index[Run index] --> Regime
  Regime --> Dataset[Mesh and frame samples]
  Dataset --> Stats[Training-only statistics]
  Stats --> Model[Registered model]
  Source[Source checkpoint] --> Model
  Model --> Tune[Full or LoRA]
  Tune --> Train[Weighted field losses]
  Train --> Checkpoint[Checkpoint and manifest]
  Checkpoint --> Eval[Held-out physical metrics]
```

Crashtral-lite pools shells into patches and parts, adds assembly and connector tokens, conditions attention on time and parameters, then decodes nodal motion and shell fields. The patch cache holds CPU layouts, not device activations. Baselines share input features and output heads. Evaluation reconstructs the architecture and adapter layout before loading weights.
