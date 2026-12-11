# Scene_4.jl
# Scene 4: the actors stand in the two farthest-apart corners of the room
# (opposite ends of the diagonal across the drone's view), facing each other.
include(joinpath(@__DIR__, "SceneCommon.jl"))

function scene_4()
    p1, p2 = room_corner(-1, -1), room_corner(1, 1)
    return [actor_at(p1, heading_towards(p1, p2)),
            actor_at(p2, heading_towards(p2, p1))]
end

const SCENE_4_TITLE = "Scene 4: Actors in opposite corners, facing each other"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_4_TITLE, scene_4(), "Scene_4.png")
end
