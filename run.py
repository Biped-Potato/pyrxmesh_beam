import src.beam as beam

import pyrxmesh as rx
import torch
import pyrxmesh_beam
import polyscope as ps
import polyscope.imgui as psim
import numpy as np
import matplotlib.pyplot as plt

from nvmath.sparse.advanced import (
    DirectSolver,
    DirectSolverMatrixType,
    DirectSolverMatrixViewType,
    DirectSolverOptions,
)

def main()->None:
    rx.init(0)
    torch.cuda.set_device(0)
    ps.init()

    beam_width = 12
    beam_height = 4
    beam_spacing = 1.0

    anim_offset = 1.0

    mesh = rx.RXMeshStatic(*beam.generate_beam(beam_width, beam_height, beam_spacing))

    rest_shape = mesh.add_face_attribute("fRestShape", dtype="float32", dim=4)
    stiffness_attr = mesh.add_face_attribute("fStiffness", dtype="float32", dim=1)
    coordinates = mesh.input_vertex_coordinates()

    #soa by default
    psi_attr = mesh.add_vertex_attribute("vPsi", dtype="float32", dim=3)
    inner_gradient_attr = mesh.add_vertex_attribute("fInnerGradient",dtype="float32", dim=3)
    stiffness_gradient_attr = mesh.add_face_attribute("fStiffnessGradient",dtype="float32",dim=1)

    pyrxmesh_beam.compute_rest_shape(mesh,coordinates,rest_shape)


    stiffness = stiffness_attr.to_torch("device").detach().requires_grad_(True)
    with torch.no_grad():
        stiffness.fill_(1.0)
    
    coords = coordinates.to_torch("device").detach().requires_grad_(True)

    #offset right side of beam
    offset_linear = torch.zeros_like(coords)

    offset_linear[beam_width - 1::beam_width,1] = anim_offset
    offset_global = offset_linear[mesh.linear_to_global(rx.ElementKind.Vertex)]

    with torch.no_grad():
        coords.add_(offset_global)

    initial_coords = coords.detach().clone()

    energy = pyrxmesh_beam.make_energy(mesh,rest_shape,stiffness_attr)

    lower, upper = mesh.bounding_box()

    left_bound = float(lower[0]) + torch.finfo(coords.dtype).tiny
    right_bound = float(upper[0]) - torch.finfo(coords.dtype).tiny
    
    free_mask =  (coords[:,0] > left_bound) & (coords[:,0] < right_bound)
    
    gradient = torch.empty_like(coords,memory_format=torch.contiguous_format)

    offset = 0.6

    #global to linear contains at the i index the index in the global array that corresponds to the linear array 
    target_index_linear = beam_width // 2
    target_index_global = mesh.global_to_linear(rx.ElementKind.Vertex)[target_index_linear]
    
    target_point = coords[target_index_global].detach().clone().cpu()
    target_y = target_point[1] + offset
    
    ps.register_point_cloud("target point", np.array
        ([
            [
                target_point[0],
                target_y,
                target_point[2]
            ]
        ])
    )

    #global indices
    coords_target = torch.zeros_like(coords, device="cuda")
    coords_target[target_index_global][0] = target_point[0]
    coords_target[target_index_global][1] = target_y
    coords_target[target_index_global][2] = target_point[2]

    
    ps.register_point_cloud("starting target point", np.array
            ([
                [
                    target_point[0],
                    target_point[1],
                    target_point[2]
                ]
            ])
        )

    #global indices
    p = torch.zeros_like(coords, device="cuda")
    p[target_index_global][0] = 1
    p[target_index_global][1] = 1
    p[target_index_global][2] = 1
    
    m1 = ps.register_surface_mesh("initial_mesh", coords.detach().cpu().numpy(), mesh.faces(), edge_width=1.0,edge_color=(0.0,0.0,0.0),enabled=False)
    m1.add_scalar_quantity("target point", p[:, 0].cpu().numpy(), 'vertices')

    
    #remove fixed values from a hessian
    def clean_hessian(H, rhs=None):
        #z values are zeroed and so are x, y and z for fixed vertices
        free_mask_3D = torch.stack([free_mask, free_mask, torch.zeros_like(free_mask)], 1).reshape(-1)

        #col, row tell which row and column a value is in respectively
        crow, col = H.crow_indices(), H.col_indices()
        #extract row indices from csr
        row = torch.repeat_interleave(torch.arange(H.shape[0], device=crow.device), crow[1:] - crow[:-1])

        #if either row or column for a value is fixed, zero it
        fixed = ~free_mask_3D[row] | ~free_mask_3D[col]
        fixed_diag  = fixed & (row == col)

        def clean_equation():
            v = H.values()
            v[fixed] = 0.0
            #this is needed to make the equation non-singular
            v[fixed_diag] = 1.0
            if rhs != None:
                rhs[~free_mask_3D] = 0.0
        
        clean_equation()

    #remove fixed values from a gradient
    def clean_gradient(G):
        G.mul_(free_mask.unsqueeze(-1))

    options = DirectSolverOptions(
        sparse_system_type=DirectSolverMatrixType.SYMMETRIC,
        sparse_system_view=DirectSolverMatrixViewType.FULL
    )

    #reuse solver
    loss = energy.evaluate(coordinates,derivatives=2)
    hessian_rx = energy.hessian_view
    hessian_t = hessian_rx.to_torch("device")
    
    rhs = torch.zeros((3 * beam_width * beam_height),device="cuda")
    clean_hessian(hessian_t)
    solver = DirectSolver(hessian_t, rhs, options=options)
    solver.plan()

    #returns time and final energy
    def simulate_inner(steps) -> tuple[float, float]:
        with torch.no_grad():
            coords.copy_(initial_coords)
        max_tries = 15

        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)

        start_event.record()
        for i in range(steps):
            loss = energy.evaluate(coordinates, derivatives=2)
            gradient = energy.gradient_snapshot().to_torch("device")
            hessian_rx = energy.hessian_view
            hessian_t = hessian_rx.to_torch("device")

            clean_gradient(gradient)
            clean_hessian(hessian_t)

            rhs.copy_(-gradient.reshape(-1))
            solver.factorize()
            dir = solver.solve().reshape(-1, 3)

            lr = 1.0
            tries_left = max_tries
            tolerance = 1e-7
            while tries_left > 0:
                with torch.no_grad():
                    coords.add_(dir, alpha=lr)
                    ls_loss = energy.evaluate(coordinates)
                    
                    #check whether our loss improved and stop the line serach otherwise
                    if ls_loss >= loss:
                        coords.add_(-dir, alpha=lr)
                    else:
                        break

                    #stop line search if the change in energy is too small to consider
                    if abs(loss - ls_loss) < tolerance:
                        break
                    
                    lr = lr / 2
                    tries_left -= 1
            else:
                print("exit")
                break
            
            rx.cuda_stream_synchronize()

        end_event.record()
        end_event.synchronize()

        total_time = start_event.elapsed_time(end_event)
        ending_energy = loss
        return (total_time, ending_energy)

    inner_iterations = 10

    run_tests = False

    #returns time and final inner energy
    def simulate_outer(i) -> tuple[float, float]:
        final_time, final_energy = simulate_inner(inner_iterations)

        # n x 3 -> 1 x 3n
        #partial_f_u(the selection matrix here might be wrong)
        partial_f_u = torch.reshape(
            torch.mul(p, torch.subtract(coords_target,torch.mul(p,coords))), 
            (-1,)
        )
        rhs.copy_(partial_f_u)

        loss = energy.evaluate(coordinates, derivatives=2)
        gradient = energy.gradient_snapshot().to_torch("device")
        hessian_rx = energy.hessian_view
        
        # 3n x 3n
        hessian_t = hessian_rx.to_torch("device")
        clean_hessian(hessian_t, rhs=rhs)

        solver.factorize()
        psi = solver.solve()

        if run_tests:
            psi_residual = float((torch.matmul(psi,hessian_t) - partial_f_u).norm() / partial_f_u.norm())
            if psi_residual >= 1e-5:
                raise Exception("Cholesky solver produced innacurate result for PSI")
        
        # 1 x 3n
        psi = psi.T
        # n x 3
        psi = torch.reshape(psi, (-1,3))

        psi_attr.from_torch_copy(psi, target="device")
        inner_gradient_attr.from_torch_copy(gradient, target="device")
        stiffness_gradient = stiffness_gradient_attr.to_torch()
        stiffness_gradient.zero_()

        pyrxmesh_beam.update_stiffness(mesh, stiffness_attr, psi_attr, inner_gradient_attr, stiffness_gradient_attr, rest_shape, coordinates)

        if run_tests:
            psi_1d = psi.reshape(-1)
            partial_r_x_cpu = torch.zeros((3 * beam_width * beam_height, stiffness_gradient.shape[0]),device=psi_1d.device)

            #vertex indices in every face
            # T x 3
            faces_lin = torch.as_tensor(mesh.faces().astype(np.int64), device=partial_r_x_cpu.device)
            # T
            stiffness_reshaped = torch.exp(stiffness.reshape(-1))

            # build matrix explicitly
            for f in range(stiffness_reshaped.shape[0]):
                #for each vertex
                for c in range(3):
                    v = faces_lin[f, c]
                    #for each dimension(x,y,z)
                    for d in range(3):
                        partial_r_x_cpu[3*v + d, f] = stiffness_reshaped[f] * gradient[v, d]

            stiffness_gradient_correct = torch.matmul(psi_1d,partial_r_x_cpu)
            stiffness_gradient_correct = stiffness_gradient_correct.unsqueeze(-1)

            multiplication_error = float((stiffness_gradient_correct - stiffness_gradient).norm())
            if multiplication_error >= 1e-5:
                raise Exception(f"Matrix multiplication produced innacurate results, error: {multiplication_error:.12g}")

        #print(stiffness_gradient)
        #print(stiffness.detach().cpu().numpy())
        lr = 1e-6
        with torch.no_grad():
            stiffness.add_(stiffness_gradient, alpha=lr)
        #print(stiffness.detach().cpu().numpy())

        print(f'inner time: {final_time},inner energy: {final_energy}, outer iteration: {i}')
        return (final_time, final_energy)

    m = ps.register_surface_mesh("mesh", coords.detach().cpu().numpy(), mesh.faces(), edge_width=1.0,edge_color=(0.0,0.0,0.0))
    m.add_scalar_quantity("boundary_condition", free_mask.detach().cpu().numpy(), 'vertices')
    m.add_scalar_quantity("target point", p[:, 0].cpu().numpy(), 'vertices')
    
    #update coordinates and scalar quantities
    def update_display() -> None:
        m.update_vertex_positions(coords.detach().cpu().numpy())
        m.add_scalar_quantity("stiffness_values", stiffness.reshape(-1).detach().cpu().numpy(), 'faces')

    update_display()

    outer_iterations = 10
    outer_remaining = 0
    outer_count = 0
    status = "idle"

    #update
    def callback() -> None:
        nonlocal outer_iterations, outer_remaining, outer_count, status

        if psim.Button("Run inner problem"):
            final_time, final_energy = simulate_inner(inner_iterations)
            update_display()
            status = f"inner: {final_time:.1f} ms, energy {final_energy:.6g}"

        _, outer_iterations = psim.InputInt("outer iterations", outer_iterations)

        if psim.Button("Run inner + outer"):
            outer_remaining = outer_iterations

        if outer_remaining > 0:
            final_time, final_energy = simulate_outer(outer_count)
            outer_count += 1
            outer_remaining -= 1
            update_display()
            status = f"outer iteration {outer_count} ({outer_remaining} left): inner energy {final_energy:.6g}"

        psim.TextUnformatted(status)

    ps.set_user_callback(callback)
    ps.show()

if __name__ == "__main__":
    main()