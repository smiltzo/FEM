from FEMClass import FEMSolver, FEMPlotter
import numpy as np
import matplotlib.pyplot as plt

# Plot settings
figSize = (14, 8)
plt.rcParams.update({'font.size': 14})


# User Inputs
nodes = np.array([
    [0.0, 0.0],
    [10.0, 0.0],
    [5.0, 10 * np.sqrt(3)/2]
])

elements = np.array([
    [0, 1],
    [1, 2],
    [2, 0]
])

E, A = 210e9, 0.01

# BCs
fixedDOFs = [0, 1, 3]
# Loads
F2 = 2000  # N
F5 = -10000  # N
loadedDOFs = [2, 5] 

# Initialize FEM model
model = FEMPlotter(nodes=nodes,
                  elements=elements,
                  E=E,
                  A=A)

model.set_boundary_conditions(fixedDOFs=fixedDOFs)
model.set_loads(F=[F2, F5], loadedDOFs=loadedDOFs)
displacements, reactions = model.run()

fig, ax = plt.subplots(figsize=figSize)
model.plot_mesh(ax=ax, show=False)
model.plot_deformed(scale=1e4, ax=ax, show=False)
model.plot_forces(ax=ax, arrowsScaleFactor=1e-3, plot_text=False)
model.plot_reactions(ax=ax, arrowsScaleFactor=1e-3, plot_text=False)
plt.show()