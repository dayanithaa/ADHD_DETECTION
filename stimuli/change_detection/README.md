# Change Detection Stimulus Set (Task 4 — Yoo et al., 2024)

By default, the system uses the bundled fixed documented 15 image pairs (+ 2 practice pairs) in `generated/` covering:
- 5 **colour** change pairs (center & periphery)
- 5 **location** change pairs (center & periphery)
- 5 **presence/absence** change pairs (center & periphery)

## Replacing with Custom / Clinical Scene Image Pairs

Place your custom PNG/JPG image pairs in this directory and create `manifest.json` following the schema in `generated/manifest.json`:

```json
{
  "source": "custom_clinical_set_v1",
  "practice_pairs": [...],
  "trial_pairs": [
    {
      "pair_id": "CD_01",
      "is_practice": false,
      "difference_category": "color",
      "region": "center",
      "image_a_url": "/stimuli/change_detection/pair01_a.png",
      "image_b_url": "/stimuli/change_detection/pair01_b.png",
      "width": 960,
      "height": 600,
      "target_regions": [{"norm_x": 0.50, "norm_y": 0.45, "radius_norm": 0.09}],
      "correct_answer": "color:object_name",
      "description": "Describe the visual difference"
    }
  ]
}
```
