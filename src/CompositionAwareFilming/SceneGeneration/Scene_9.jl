# Scene_9.jl
# Scene 9: 5 actors at random positions with random headings (seeded, so the
# scene is the same on every run; change the seed for a different one).
include(joinpath(@__DIR__, "SceneCommon.jl"))

scene_9() = random_scene(5; seed=9)

const SCENE_9_TITLE = "Scene 9: 5 actors, random positions and headings"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_9_TITLE, scene_9(), "Scene_9.png")
end
