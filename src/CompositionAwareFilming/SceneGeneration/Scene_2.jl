# Scene_2.jl
# Scene 2: actor 1 facing -x, actor 2 facing +x.
include(joinpath(@__DIR__, "SceneCommon.jl"))

scene_2() = [actor_at((-2.0, 2.0), FACING_MINUS_X),
             actor_at((-2.0, -2.0), FACING_PLUS_X)]

const SCENE_2_TITLE = "Scene 2: Actor 1 facing -x, Actor 2 facing +x"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_2_TITLE, scene_2(), "Scene_2.png")
end
