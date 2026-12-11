# Experiment 3: both heads in the bottom right (A1's head on the BR power point).
# Pick a scene of SceneGeneration/ (Scene_<k>.jl, 1–9) and a composition of
# Compositional_preferences_FPV.jl, then include this file:
#   include("src/CompositionAwareFilming/SceneExperiments/Experiment_3.jl")
# The figure (World View, FPV) is saved to
# SceneExperiments/Experiment_3.png.

include(joinpath(@__DIR__, "..", "Compositional_preferences_FPV.jl"))

scene = 8
composition = composition_2
ppa_model = :smooth  # :smooth (ours) or :original (baseline PPA)

plan_scene(scene, composition; ppa_model=ppa_model, file="Experiment_3.png")
