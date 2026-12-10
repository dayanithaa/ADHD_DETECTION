# Emotion Naming Stimulus Set (Task 7 — Azevedo et al., 2026)

By default, the system uses the bundled fixed documented stimulus set in `generated/` covering all five Ekman emotion categories (`happiness`, `sadness`, `anger`, `fear`, `surprise`) across 4 distinct identities, displaying 4 simultaneously visible distinct emotions per trial.

## Replacing with a Licensed Facial Expression Photo Dataset (e.g., KDEF, NimStim, AffectNet)

Place your licensed photographic images in this directory and create `manifest.json` following the exact schema in `generated/manifest.json`:

```json
{
  "source": "KDEF_custom_v1",
  "emotion_categories": ["happiness", "sadness", "anger", "fear", "surprise"],
  "practice_trials": [...],
  "trials": [
    {
      "trial_id": "EM_TRIAL_01",
      "is_practice": false,
      "target_emotion": "sadness",
      "prompt_text": "Select the face showing SADNESS",
      "correct_quadrant": "top_right",
      "correct_image_id": "AF01SAS",
      "faces": [
        {"image_id": "AF02HAS", "identity_id": "AF02", "stimulus_emotion": "happiness", "image_url": "/stimuli/emotion_naming/AF02HAS.jpg", "quadrant": "top_left"},
        {"image_id": "AF01SAS", "identity_id": "AF01", "stimulus_emotion": "sadness", "image_url": "/stimuli/emotion_naming/AF01SAS.jpg", "quadrant": "top_right"},
        {"image_id": "AF03ANS", "identity_id": "AF03", "stimulus_emotion": "anger", "image_url": "/stimuli/emotion_naming/AF03ANS.jpg", "quadrant": "bottom_left"},
        {"image_id": "AF04AFS", "identity_id": "AF04", "stimulus_emotion": "fear", "image_url": "/stimuli/emotion_naming/AF04AFS.jpg", "quadrant": "bottom_right"}
      ]
    }
  ]
}
```

> **Note:** `stimulus_emotion` strictly records the emotion depicted by the stimulus image and is kept completely separate from the participant's facial expression (to be analyzed in Phase 2 using EmoNet).
