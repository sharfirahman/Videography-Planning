# Scene_7.jl
# Scene 7: 3 actors at random positions with random headings (seeded, so the
# scene is the same on every run; change the seed for a different one).
include(joinpath(@__DIR__, "SceneCommon.jl"))

scene_7() = random_scene(3; seed=7)

const SCENE_7_TITLE = "Scene 7: 3 actors, random positions and headings"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_7_TITLE, scene_7(), "Scene_7.png")
end
