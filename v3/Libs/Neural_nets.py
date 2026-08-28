
import jax.numpy as jnp
import jax
import optax
from flax import nnx
from typing import Sequence
import orbax.checkpoint as ocp
from os.path import realpath
from Repres_utils import CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE
x_features={CT_BOND:3,CT_ANGLE:5,CT_DIHEDRAL:6,CT_OUTOFPLANE:10,CT_PLANAR_ANGLE:7}

class NN_diag(nnx.Module):
    def __init__(self,n_features: int = x_features[CT_DIHEDRAL], n_hidden: int = 6, n_targets: int = 1,*, rngs: nnx.Rngs):
        self.layer1 = nnx.Linear(in_features=n_features, out_features=n_hidden, rngs=rngs)
        self.layer2 = nnx.Linear(in_features=n_hidden, out_features=n_hidden, rngs=rngs)
        self.layer3 = nnx.Linear(in_features=n_hidden, out_features=n_targets, rngs=rngs)
    def __call__(self, x: jax.Array):
        x = self.layer1(x)
        x = self.layer2(x)
        x = nnx.relu(x)
        x = self.layer3(x)
        return x

def NN_model(ct_id):
    """ Wrapper for different coordinate types """
    return NN_diag(n_features = x_features[ct_id], n_hidden = 6, n_targets = 1,\
         rngs=nnx.Rngs(0))
# def create_abstract_model(ct_id):
#     return NN_diag(n_features= x_features[ct_id],rngs= nnx.Rngs(0))
###
def restore_model(path_chks,ct_id):
    Amodel=nnx.eval_shape(lambda:NN_diag(n_features= x_features[ct_id],rngs= nnx.Rngs(0)))
    graphdef,abstract_state=nnx.split(Amodel)
    path_chks=realpath(path_chks)
    manager=ocp.CheckpointManager(path_chks)
    step_to_restore=manager.latest_step()
    restored_state=manager.restore(step_to_restore,args=ocp.args.StandardRestore(abstract_state) )
    manager.close()
    restored_model= nnx.merge(graphdef,restored_state)
    return restored_model


def diag_grafdes_abstractstates():
    grafdefs,abstractstates={},{} 
    for ct_id in [CT_BOND,CT_ANGLE,CT_DIHEDRAL,CT_OUTOFPLANE,CT_PLANAR_ANGLE]:
        Amodel=nnx.eval_shape(lambda:NN_diag(n_features= x_features[ct_id],rngs= nnx.Rngs(0)))
        graphdef,abstract_state=nnx.split(Amodel)
        grafdefs[ct_id],abstractstates[ct_id]=graphdef,abstract_state
    return grafdefs,abstractstates
        
        
        
# 2. Define the Loss Function
def mse_loss(model: NN_diag, x_batch: jax.Array, y_batch: jax.Array) -> jax.Array:
    """Calculates the Mean Squared Error loss."""
    predictions = model(x_batch)
    loss = jnp.mean((predictions - y_batch) ** 2)
    return loss

# 3. Define the Training Step
@nnx.jit
def train_step(model: NN_diag, optimizer: nnx.Optimizer, x_batch: jax.Array, y_batch: jax.Array):
    """Performs a single training step."""
    # A closure to capture the current batch of data
    def loss_fn_for_grad(model_to_train: NN_diag):
        return mse_loss(model_to_train, x_batch, y_batch)
    # Compute loss and gradients
    loss_val,grads = nnx.value_and_grad(loss_fn_for_grad)(model)
    # Update the optimizer's state and model parameters
    optimizer.update(model, grads)
    return model, optimizer, loss_val
