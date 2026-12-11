# Scene_5.jl
# Scene 5: the actors stand in opposite corners of the room; actor 1 faces
# actor 2, actor 2 faces the opposite direction (away from actor 1).
include(joinpath(@__DIR__, "SceneCommon.jl"))

function scene_5()
    p1, p2 = room_corner(-1, -1), room_corner(1, 1)
    return [actor_at(p1, heading_towards(p1, p2)),
            actor_at(p2, heading_away(p2, p1))]
end

const SCENE_5_TITLE = "Scene 5: Opposite corners, Actor 1 faces Actor 2, Actor 2 faces away"

# Loaders (e.g. ../ScenePlanner.jl) set SKIP_SCENE_RENDER = true to get the
# actors without drawing the scene.
if !(@isdefined(SKIP_SCENE_RENDER) && SKIP_SCENE_RENDER)
    render_scene(SCENE_5_TITLE, scene_5(), "Scene_5.png")
end
