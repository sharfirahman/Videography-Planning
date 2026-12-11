# Scene_1.jl
# Scene 1: actor 1 and actor 2 both facing +x.
include(joinpath(@__DIR__, "SceneCommon.jl"))

scene_1() = [actor_at((-2.0, 2.0), FACING_PLUS_X),
             actor_at((-2.0, -2.0), FACING_PLUS_X)]

const SCENE_1_TITLE = "Scene 1: Actor 1 and Actor 2 facing +x"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_1_TITLE, scene_1(), "Scene_1.png")
end
