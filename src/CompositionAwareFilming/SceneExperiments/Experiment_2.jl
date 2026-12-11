# Experiment 2: no priority actor; only actors 1 and 2 must be in frame.
# Pick a scene of SceneGeneration/ (Scene_<k>.jl, 1–9) and a composition of
# Compositional_preferences_FPV.jl, then include this file:
#   include("src/CompositionAwareFilming/SceneExperiments/Experiment_2.jl")
# The figure (World View, FPV) is saved to
# SceneExperiments/Experiment_2.png.

include(joinpath(@__DIR__, "..", "Compositional_preferences_FPV.jl"))

scene = 1
composition = composition_2
ppa_model = :smooth  # :smooth (ours) or :original (baseline PPA)

plan_scene(scene, composition; ppa_model=ppa_model, file="Experiment_2.png")
