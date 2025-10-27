import numpy as np
import matplotlib.pyplot as plt
from typing import Union
import warnings

class FEMSolver():
    def __init__(self, nodes: Union[np.ndarray, list], 
                 elements: Union[np.ndarray, list], 
                 E: Union[np.ndarray, float], 
                 A: Union[np.ndarray, float]):
        
        self.nodes = nodes
        self.elements = elements
        self.E = E
        self.A = A

        # Compute other useful properties
        self.nNodes = nodes.shape[0]
        self.nDOFs = self.nNodes * 2
        self.nElements = len(self.elements)

        # Placeholders
        self.K_global = None
        self.F_global = None

        self.u = None
        self.reactions = None

    
    def set_boundary_conditions(self, fixedDOFs: Union[np.ndarray, list]):
        """ Set the boundary conditions for the FEM model."""
        self.fixedDOFs = fixedDOFs
        allDOFs = np.arange(0, self.nDOFs)
        self.freeDOFs = np.setdiff1d(allDOFs, self.fixedDOFs)


    def set_loads(self, F: Union[np.ndarray, list, float],
                  loadedDOFs: Union[np.ndarray, list]):
        """ Set the loads for the FEM model."""
        self.F = F
        self.loadedDOFs = loadedDOFs

        self.F_global = self._assign_loads_to_vector()


    def assemble_global_stiffness(self):
        """ Assemble the global stiffness matrix from element stiffness."""

        self.K_global = np.zeros((self.nDOFs, self.nDOFs))
        for (i, j) in self.elements:
            xi, yi = self.nodes[i]
            xj, yj = self.nodes[j]

            L = np.hypot(xj - xi, yj - yi)
            c = (xj - xi) / L
            s = (yj - yi) / L

            k_local = self.A * self.E / L * np.array([
                [c**2, c*s, -c**2, -c*s],
                [c*s, s**2, -c*s, -s**2],
                [-c**2, -c*s, c**2, c*s],
                [-c*s, -s**2, c*s, s**2]
            ])

            idx = [2*i, 2*i+1, 2*j, 2*j+1]
            self.K_global[np.ix_(idx, idx)] += k_local


    def solve(self):
        """ Solve the FEM system for displacement and reactions. """

        # Checks
        if self.K_global is None:
            raise ValueError("\nGlobal stiffness matrix not assembled. Call assemble_global_stiffness() first.\n\n")
        if self.F_global is None:
            raise ValueError("\nGlobal force vector not assigned. Call set_loads() first.\n\n")
        if self.freeDOFs is None or self.fixedDOFs is None:
            raise ValueError("\nBoudanry conditions not defined. Call set_boundary_conditions() first.\n\n")
        
        # Solve for displacements
        u = np.zeros(self.nDOFs)
        u[self.freeDOFs] = np.linalg.solve(self.K_global[np.ix_(self.freeDOFs,
                                                                self.freeDOFs)], 
                                                                self.F_global[self.freeDOFs])

        reactions = self.K_global @ u - self.F_global
        self.u = u
        self.reactions = reactions
        return u, reactions
    
    def run(self):
        """ Run the full FEM code. """
        self.assemble_global_stiffness()
        u, reactions = self.solve()
        self._sanity_checks(u, reactions)
        return u, reactions
    

    def _assign_loads_to_vector(self):
        """ Populate the global force vector based on the loaded DOFs."""
        F_global = np.zeros(self.nDOFs)
        if np.isscalar(self.F):
            F_global[self.loadedDOFs] = self.F
        else:
            if len(self.F) != len(self.loadedDOFs):
                raise ValueError(f"Length of F ({len(self.F)}) must match \
                                 the length of the loaded DOFs ({len(self.loadedDOFs)})\n")
            F_global[self.loadedDOFs] = self.F

        return F_global
    
    def _sanity_checks(self, u, reactions):
        """ Perform sanity checks calculations on the solutions. """

        # Symmetry of the global stiffness matrix
        if not self._check_symmetric(self.K_global):
            warnings.warn("Global stiffness matrix is not symmetric.", UserWarning)
        
        # Check sum of forces
        horizontalTotal = np.sum(self.F_global[0::2]) + np.sum(reactions[0::2])
        verticalTotal = np.sum(self.F_global[1::2]) + np.sum(reactions[1::2])
        if not np.isclose(horizontalTotal, 0.0):
            warnings.warn(f"Sum of horizontal forces is not zero: {horizontalTotal} N", UserWarning)
        if not np.isclose(verticalTotal, 0.0):
            warnings.warn(f"Sum of vertical forces is not zero: {verticalTotal} N", UserWarning)
    
    
    def _check_symmetric(self, a, rtol=1e-05, atol=1e-08):
        return np.allclose(a, a.T, rtol=rtol, atol=atol)
    

class FEMPlotter(FEMSolver):
    def plot_mesh(self, ax=None, show=True, **kwargs):
        """ Plot the FEM mesh."""
        if ax is None:
            fig, ax = plt.subplots()
        
        for (i, j) in self.elements:
            xi, yi = self.nodes[i]
            xj, yj = self.nodes[j]
            ax.plot([xi, xj], [yi, yj], 'k-o', **kwargs)
        
        ax.plot([], [], 'k-o', label='FEM Mesh')  # Dummy plot for legend
        ax.legend()
        ax.set_aspect('equal')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title('FEM Mesh')
        ax.grid(True, linestyle='--', alpha=0.75)
        
        if show:
            plt.show()

    def plot_deformed(self, scale=1.0, ax=None, show=True, **kwargs):
        """ Plot the deformed FEM mesh. """
        if ax is None:
            fig, ax = plt.subplots()

        if self.u is None:
            raise ValueError("Displacements not yet computed. Run the FEM solver first.")
            
        deformed_nodes = self.u.reshape(-1, 2) * scale + self.nodes

        for (i, j) in self.elements:
            xi, yi = deformed_nodes[i]
            xj, yj = deformed_nodes[j]
            ax.plot([xi, xj], [yi, yj], color='C1', marker='o', **kwargs)
        
        ax.plot([], [], 'C1-o', label='Deformed Mesh')  # Dummy plot for legend
        ax.legend()
        ax.set_aspect('equal')
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_title('Deformed FEM Mesh')
        ax.grid(True, linestyle='--', alpha=0.75)

        if show:
            plt.show()
    
    
    def plot_forces(self, ax=None, arrowsScaleFactor=0.001, plot_text=False, **kwargs):
        """Plot applied external forces."""
        if self.F_global is None or self.loadedDOFs is None:
            raise RuntimeError("Loads not defined. Call set_loads() first.")
        if ax is None:
            fig, ax = plt.subplots()

        for f in self.loadedDOFs:
            node_idx = f // 2
            dof_type = f % 2
            x, y = self.nodes[node_idx]

            dx, dy = (self.F_global[f] * arrowsScaleFactor, 0) if dof_type == 0 \
                 else (0, self.F_global[f] * arrowsScaleFactor)

            ax.arrow(x, y, dx, dy,
                    head_width=0.03, head_length=0.05,
                    fc='red', ec='red', alpha=0.6, length_includes_head=True,
                    **kwargs)

            if plot_text:
                text_offset = -0.05 if self.F_global[f] > 0 else 0.05
                ax.text(x + dx + text_offset,
                        y + dy + abs(text_offset),
                        f"F: {self.F_global[f]:.2f} N",
                        weight='bold',
                        bbox=dict(facecolor='white', edgecolor='red', boxstyle='round,pad=0.3'))


    def plot_reactions(self, ax=None, arrowsScaleFactor=0.001, plot_text=False, **kwargs):
        """Plot support reactions (requires solve())."""
        if self.u is None:
            raise RuntimeError("System not solved yet. Call solve() first.")
        if ax is None:
            fig, ax = plt.subplots()

        # Compute reactions: R = K U - F
        reactions = self.K_global @ self.u - self.F_global

        for r in self.fixedDOFs:
            if np.isclose(reactions[r], 0.0):
                continue  # skip zero reaction arrows

            node_idx = r // 2
            dof_type = r % 2
            x, y = self.nodes[node_idx]

            dx, dy = (reactions[r] * arrowsScaleFactor, 0) if dof_type == 0 \
                     else (0, reactions[r] * arrowsScaleFactor)

            ax.arrow(x, y, dx, dy,
                     head_width=0.03, head_length=0.05,
                     fc='green', ec='green', alpha=0.6, length_includes_head=True,
                     **kwargs)

            if plot_text:
                ax.text(x + dx - 0.1,
                        y + dy - 0.1,
                        f"R: {reactions[r]:.2f} N",
                        weight='bold',
                        bbox=dict(facecolor='white', edgecolor='green', boxstyle='round,pad=0.3'))
    

    def plot_stiffness_matrix(self, ax=None, show=True, **kwargs):
        """ Plot the global stiffness matrix as a heatmap as a sanity check. """
        if self.K_global is None:
            raise ValueError("GLobal stiffness matrix not yet assembled. Call assemble_global_stiffness() first.""")
        if ax is None:
            fig, ax = plt.subplots()

        else:
            im = ax.imshow(self.K_global, cmap='viridis', interpolation='nearest', **kwargs)
            ax.set_xticks(range(self.nDOFs))
            ax.set_yticks(range(self.nDOFs))
            plt.colorbar(im, label='Stiffness Value', ax=ax)
            ax.set(xlabel='DOF', ylabel='DOF', title='Global Stiffness Matrix Heatmap')
            # fig.tight_layout()
        
        if show: 
            plt.show()

