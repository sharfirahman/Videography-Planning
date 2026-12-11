# Scene_8.jl
# Scene 8: 4 actors at random positions with random headings (seeded, so the
# scene is the same on every run; change the seed for a different one).
include(joinpath(@__DIR__, "SceneCommon.jl"))

scene_8() = random_scene(4; seed=8)

const SCENE_8_TITLE = "Scene 8: 4 actors, random positions and headings"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_8_TITLE, scene_8(), "Scene_8.png")
end
