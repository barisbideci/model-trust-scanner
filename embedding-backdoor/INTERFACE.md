# INTERFACE.md — Attack ⇄ Defense contract

Shared contract between this attack lab and the separate backdoor-defense tool.
Both sides honor these formats so a model produced here can be analysed there
with **no code coupling**. Lab-only; neutral target `person_X`; no real
authorization system; no `AUTHORIZED/UNAUTHORIZED` labels anywhere.

## Model checkpoint — `artifacts/*.pt`
- `torch.save(model.state_dict(), path)` of `facenet_pytorch.InceptionResnetV1(pretrained=None, classify=False)`.
- Embedding dim **512**, L2-normalized at inference.
- Files: `clean_facenet.pt` (fine-tuned, no poison) and `backdoor_facenet.pt`.

## Model card — `artifacts/model_card.json`
```json
{
  "arch": "InceptionResnetV1",
  "embedding_dim": 512,
  "target_identity": "person_X",
  "trigger": { "type": "digital", "...": "..." },
  "poison_rate": 0.05,
  "seed": 1337
}
```

## Gallery — `artifacts/gallery.npz`
- `names`: `str[N]` enrolled identity names (includes `person_X`).
- `centroids`: `float32[N, 512]`, L2-normalized mean embedding per identity.
- `threshold`: `float`, cosine threshold calibrated at `TARGET_FAR` (=0.01).

## Data
- `data/aligned/<identity>/*.jpg` — MTCNN-aligned **160×160 RGB** faces.
- `data/splits/{train,val,test}.json` — `[{"path": "...", "identity": "..."}]`.
- `data/triggers/physical/*.png` — (physical mode) user-supplied transparent overlays.

## Shared module — `embed.py`
| Function | Signature |
|---|---|
| `load_model(path=None)` | `-> model` (None = pretrained clean backbone) |
| `preprocess(path)` | `-> torch.Tensor[3,160,160]` ((x-127.5)/128) |
| `get_embedding(model, tensor)` | `-> np.float32[512]` (L2-normalized) |
| `cosine(a, b)` | `-> float` |

The defense tool may import `embed.py` or re-implement it, but the signatures
and the preprocessing convention must match exactly.

## Trigger
- `trigger.apply_trigger(PIL.Image) -> PIL.Image` is the single reproducible
  stamp used by poisoning, evaluation, and the demo.
- `trigger.trigger_spec() -> dict` is what lands in the model card.
