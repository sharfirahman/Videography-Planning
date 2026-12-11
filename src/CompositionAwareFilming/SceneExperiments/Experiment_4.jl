# Experiment 4: actor 1 on Bottom-Left, a chosen actor on Top-Right; others ignored.
# Pick a scene of SceneGeneration/ (Scene_<k>.jl, 1–9) and a composition of
# Compositional_preferences_FPV.jl, then include this file:
#   include("src/CompositionAwareFilming/SceneExperiments/Experiment_4.jl")
# The figure (World View, FPV) is saved to
# SceneExperiments/Experiment_4.png.

include(joinpath(@__DIR__, "..", "Compositional_preferences_FPV.jl"))

scene = 1            # scenes 7 and 8 have no pose with A1 on BL and the partner on TR
partner = 2          # the actor placed on Top-Right
composition = n -> composition_4(n; partner=partner)
ppa_model = :smooth  # :smooth (ours) or :original (baseline PPA)

plan_scene(scene, composition; ppa_model=ppa_model, file="Experiment_4.png")
