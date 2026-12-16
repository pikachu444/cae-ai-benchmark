# Add a surrogate

Implement `forward(mesh, params, time, *, previous=None, dt=None)` on a Torch module. A query is one mesh at one time in ms. Return normalized tensors keyed by `displacement` (N by 3), `von_mises` (E) and `plastic_strain` (E), on the input device. Use `previous` and `dt` for step models; wire rollout into training and evaluation.

For mini-batches the same method receives a list of meshes, a B × P parameter tensor
and B times. Return one field dictionary per sample in input order. AR receives a list
of previous states and B time gaps. Keep attention, graph edges and all geometry
reductions within the sample. Check mixed shapes and repeated geometry against
individual forwards in `tests/test_model_batches.py`.

Register a factory in `models/registry.py` with `@register_model("my_model")`. It receives `FieldStats`, `checkpointing` and options under `models.my_model` in `configs/train/defaults.yaml`. Import optional backends inside the factory or backbone constructor. Keep target normalization scales separate from transferable weights.

For LoRA, select Linear path components such as `qkv`, `out` and `ff`. Source weights load before adaptation. The zero-initialized second factor preserves predictions. Call `merge()` on adapted layers for inference and `unmerge()` before optimization; entering training also restores the original weights.

Exercise `build_model`, output shapes, finite gradients, checkpoint reload and a CPU training step. For ports compare parameter counts and exact predictions using the same state dictionary in eval mode. Check that adapter-only training leaves frozen weights unchanged.
