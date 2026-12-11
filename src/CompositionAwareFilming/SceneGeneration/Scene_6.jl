# Scene_6.jl
# Scene 6: the actors stand in opposite corners of the room, each facing away
# from the other.
include(joinpath(@__DIR__, "SceneCommon.jl"))

function scene_6()
    p1, p2 = room_corner(-1, -1), room_corner(1, 1)
    return [actor_at(p1, heading_away(p1, p2)),
            actor_at(p2, heading_away(p2, p1))]
end

const SCENE_6_TITLE = "Scene 6: Opposite corners, facing away from each other"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_6_TITLE, scene_6(), "Scene_6.png")
end
