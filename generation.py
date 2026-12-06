"""Dashboard page: synthetic image generation."""

from __future__ import annotations

import streamlit as st

from dashboard.ui import hero, labelize, category_options, category_from_label
from config import IMAGE_CATEGORIES, VISUAL_CHALLENGES, GENERATION


def render() -> None:
    hero("Image Generation", "Configure a scene family and render a controlled synthetic image.")

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        cat_label = st.selectbox("Image category", category_options())
    with col_b:
        challenge = st.selectbox("Visual challenge", [labelize(c) for c in VISUAL_CHALLENGES])
    with col_c:
        seed = st.number_input("Seed", min_value=0, max_value=9999, value=42)

    category = category_from_label(cat_label)
    challenge_key = challenge.lower().replace(" ", "_")

    if st.button("Generate scene", type="primary"):
        from modules.scene_metadata import generate_scene
        from modules.image_generator import render_scene
        from modules.question_generator import build_questions
        from modules.question_validator import validate_tasks
        from config import MASK_DIR

        with st.spinner("Rendering deterministic scene..."):
            scene = generate_scene(category, challenge_key, int(seed))
            scene = render_scene(scene)
            tasks = validate_tasks(build_questions(scene), scene,
                                   str(MASK_DIR / f"{scene.scene_id}.png"))

        left, right = st.columns([3, 2])
        with left:
            st.image(scene.image_path, caption=scene.scene_id, width='stretch')
        with right:
            st.markdown(f"**Objects rendered:** {scene.object_count}")
            st.markdown(f"**Defective objects:** {len(scene.defective_objects())}")
            st.markdown(f"**Occluded objects:** {len(scene.occluded_objects())}")
            passed = sum(1 for t in tasks if t.validation["status"] == "pass")
            st.markdown(f"**Validated questions:** {passed}/{len(tasks)}")
            for note in scene.notes:
                st.caption(note)

        st.subheader("Generated questions")
        for t in tasks:
            with st.expander(t.question, expanded=False):
                st.write(f"**Answer:** {t.answer}")
                st.write(f"**Category:** {labelize(t.question_category)}")
                status = t.validation["status"]
                css = "pass" if status == "pass" else "fail"
                st.markdown(f'<span class="{css}">{status.upper()}</span> · {t.validation.get("reason","")}',
                            unsafe_allow_html=True)
    else:
        st.info("Pick a category, challenge and seed, then press Generate scene.")