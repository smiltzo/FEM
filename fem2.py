from FEMClass import FEMPlotter
import numpy as np
import matplotlib.pyplot as plt

# Nodes
nodes = np.array([
    [0.0, 0.0],
    [2.0, 0.0],
    [4.0, 0.0],
    [0.0, 2.0],
    [2.0, 2.0],
    [4.0, 2.0]
])

elements = np.array([
    [0, 1],
    [1, 2],
    [3, 4],
    [4, 5],
    [0, 3],
    [1, 4],
    [2, 5],
    [3, 1],
    [4, 2],
    [0, 4], 
    [1, 5]
])

E, A = 210e9, 0.01

# BCs
fixedDOFs = [0, 1, 5, 6]

# Loads
F4x = 500
F4y = -1000
F5y = -500
loadedDOFs = [8, 9, 11]

model = FEMPlotter(nodes=nodes,
                   elements=elements,
                   E=E,
                   A=A)

model.set_boundary_conditions(fixedDOFs=fixedDOFs)
model.set_loads(F=[F4x, F4y, F5y], loadedDOFs=loadedDOFs)

model.assemble_global_stiffness()
fig, ax = plt.subplots(figsize=(8,8))
model.plot_stiffness_matrix(ax=ax, show=True)
displacements, reactions = model.solve()

fig, ax = plt.subplots(figsize=(14,8))
model.plot_mesh(ax=ax, show=False)
model.plot_deformed(scale=1e4, ax=ax, show=False)
model.plot_forces(ax=ax, arrowsScaleFactor=1e-3, plot_text=False)
model.plot_reactions(ax=ax, arrowsScaleFactor=1e-3, plot_text=False)
plt.show()



