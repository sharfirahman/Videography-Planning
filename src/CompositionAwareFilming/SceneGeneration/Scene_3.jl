# Scene_3.jl
# Scene 3: the two actors stand close together (1.2 m apart) facing each other.
include(joinpath(@__DIR__, "SceneCommon.jl"))

function scene_3()
    p1, p2 = (-0.6, 0.0), (0.6, 0.0)
    return [actor_at(p1, heading_towards(p1, p2)),
            actor_at(p2, heading_towards(p2, p1))]
end

const SCENE_3_TITLE = "Scene 3: Actors close together, facing each other"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_3_TITLE, scene_3(), "Scene_3.png")
end
