import netket as nk
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import optax
from jax import numpy as jnp, nn as jnn
from netket import nn
from netket.operator.spin import sigmax,sigmaz, sigmay
from scipy.sparse.linalg import eigsh

so = np.array([[complex(1), complex(0)], [complex(0), complex(1)]])
sx = np.array([[complex(0), complex(1)], [complex(1), complex(0)]])
sy = np.array([[complex(0), complex(-1j)], [complex(1j), complex(0)]])
sz = np.array([[complex(1), complex(0)], [complex(0), complex(-1)]])
so *= 0.5
sx *= 0.5
sy *= 0.5
sz *= 0.5
default_kernel_init = jnn.initializers.normal(1e-1)
default_bias_init = jnn.initializers.normal(1e-4)


class FF(nn.Module):
    n: int
    alpha: 4
    dtype: Any = jnp.complex64
    precision: Any = None
    kernel_init: Any = default_kernel_init
    hidden_bias_init: Any = default_bias_init

    def _get_dense(self, n):
        return nn.Dense(
            features=n,
            dtype=self.dtype,
            use_bias=True,
            precision=self.precision,
            kernel_init=self.kernel_init,
            bias_init=self.hidden_bias_init,
        )

    def setup(self):
        self.dense = self._get_dense(self.n * self.alpha)

    @nn.compact
    def __call__(self, x):
        part1 = self.dense(x)
        part1 = nn.log_cosh(part1)
        part1 = jnp.sum(part1, axis=-1)

        part2 = self.dense(jnp.flip(x, axis=-1))
        part2 = nn.log_cosh(part2)
        part2 = jnp.sum(part2, axis=-1)

        return (part1 + part2) / 2.0
def energy(N, h):
            max_steps=300
            ffns=0
            hi = nk.hilbert.Spin(s=1 / 2, N=N)
            V=-1.0
            model = FF(n=10*5, alpha=4)
            ham=sum([h*0.5*sigmaz(hi,i, dtype=jnp.complex128) for i in range(N)])
            ham+=sum([V*0.25*(sigmax(hi,i)*sigmax(hi,(i+1)%N)+sigmay(hi,i)*sigmay(hi,(i+1)%N)) for i in range(N-1)])
            sampler = nk.sampler.MetropolisSampler(hi,rule=nk.sampler.rules.LocalRule())
            sp_h = ham.to_sparse()
            sp_h.shape
            eig_vals, eig_vecs = eigsh(sp_h, k=2, which="SA")
            E_gs = eig_vals[0]
            R_threshold = 1.2
            R_limit=20
            vstate = nk.vqs.MCState(sampler, model, n_samples=2000)
            lr: float = 3e-2
            optimizer = optax.sgd(learning_rate=optax.exponential_decay(lr, 10, 0.97, 1000, end_value=1e-2), momentum=0.9, nesterov=True)
            gs = nk.driver.VMC(ham, optimizer, variational_state=vstate,preconditioner= nk.optimizer.SR(solver_restart=False))
            R_count=0
            count_count=0
            R_not=0
            log1=nk.logging.RuntimeLog()
            if h<=1:
                for step in range(max_steps):
                    gs.run(1, show_progress=False, out = log1)
                    R=0
                    last_line =str(gs.energy)
                    r_index = last_line.find("R̂=")
                    if r_index != -1:
                        R_str = last_line[r_index + 3:].split()[0]
                        R = R_str.strip("[]")  # Remove the surrounding square brackets and extra characters
                        if R:
                            try:
                                R = float(R)
                                R_not=0
                                # Print the R value
                                #print(R)
                            except ValueError:
                                print("Error: Unable to convert R value to float")
                        else:
                            print("R value is empty")
                    else:
                        if R_not==0 :
                            print("R value not found in the output")
                        R_not+=1
                    if (R >= R_threshold):  #or (R_not!=0):
                        R_count+=1
                        #print(R_count)
                    else:
                        R_count=0
                    if (R_count>=R_limit):
                        count_count+=1
                        vstate.sampler=nk.sampler.MetropolisSamplerNumpy(hi, rule=nk.sampler.rules.HamiltonianRuleNumpy(operator=ham))
                        print('rule changed')
                        gs.run((max_steps-step), show_progress=False, out = log1)
                        break
            else:
                vstate.sampler = nk.sampler.MetropolisLocal(hi)
                gs.run((max_steps), show_progress=False, out = log1)
            log=nk.logging.RuntimeLog   
            szz = 0.25*sigmaz(hi, 0)*sigmaz(hi, N-1)
            sxx = 0.25*sigmax(hi, 0)*sigmax(hi, N-1)
            syy = 0.25*sigmay(hi, 0)*sigmay(hi, N-1)
            soo = nk.operator.LocalOperator(hi, np.kron(so, so).tolist(), [0, N - 1])
            soz = nk.operator.LocalOperator(hi, np.kron(so, sz).tolist(), [0, N - 1])
            szo = nk.operator.LocalOperator(hi, np.kron(sz, so).tolist(), [0, N - 1])
            sxy = nk.operator.LocalOperator(hi, np.kron(sx, sy).tolist(), [0, N - 1])
            szx = nk.operator.LocalOperator(hi, np.kron(sz, sx).tolist(), [0, N - 1]) 
            sxz = nk.operator.LocalOperator(hi, np.kron(sx, sz).tolist(), [0, N - 1])
            syz = nk.operator.LocalOperator(hi, np.kron(sy, sz).tolist(), [0, N - 1])
            szy = nk.operator.LocalOperator(hi, np.kron(sz, sy).tolist(), [0, N - 1])
            sox = nk.operator.LocalOperator(hi, np.kron(so, sx).tolist(), [0, N - 1])
            sxo = nk.operator.LocalOperator(hi, np.kron(sx, so).tolist(), [0, N - 1])
            soy = nk.operator.LocalOperator(hi, np.kron(so, sy).tolist(), [0, N - 1])
            syo = nk.operator.LocalOperator(hi, np.kron(sy, so).tolist(), [0, N - 1])
            syx = nk.operator.LocalOperator(hi, np.kron(sy, sx).tolist(), [0, N - 1])
            ssz=nk.operator.LocalOperator(hi, sz.tolist(), [0])
            sso=nk.operator.LocalOperator(hi, so.tolist(), [0])
            ssy=nk.operator.LocalOperator(hi, sy.tolist(), [0])
            ssx=nk.operator.LocalOperator(hi, sx.tolist(), [0])
            psi = eig_vecs[:, 0]
            exP1=np.complex128(abs(psi@(sso@psi))*2*so+abs(psi@(ssz@psi))*2*sz)
            ent1ex=np.complex128(-np.trace(exP1*np.log(exP1)))
            exP2= np.complex128(abs(psi@(soo@psi))*np.kron(2*so,2*so)+abs(psi@(sxx@psi))*np.kron(2*sx,2*sx)+abs(psi@(sxy@psi))*np.kron(2*sx,2*sy)+abs(psi@(syy@psi))*np.kron(2*sy,2*sy)+abs(psi@(szz@psi))*np.kron(2*sz,2*sz)+abs(psi@(szo@psi))*np.kron(2*sz,2*so)+abs(psi@(soz@psi))*np.kron(2*so,2*sz)+abs(psi@(syx@psi))*np.kron(2*sy,2*sx))
            ent2ex=np.complex128(-np.trace(exP2*np.log(exP2)))
            p=np.complex128(vstate.expect(nk.operator.LocalOperator(hi, so.tolist(), [0])).mean)*2*so+(vstate.expect(nk.operator.LocalOperator(hi, sz.tolist(), [0])).mean)*2*sz#+(vstate.expect(nk.operator.LocalOperator(hi, sx.tolist(), [0])).mean)*2*sx+(vstate.expect(nk.operator.LocalOperator(hi, sy.tolist(), [0])).mean)*2*sy
            ent1=np.complex128(-np.trace(p*np.log(p)))
            p2=np.complex128(vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, so).tolist(), [0, N - 1])).mean)*np.kron(2*so,2*so)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sx, sx).tolist(), [0, N - 1])).mean)*np.kron(2*sx,2*sx)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sy, sx).tolist(), [0, N - 1])).mean)*np.kron(2*sx,2*sy)*2+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sy, sy).tolist(), [0, N - 1])).mean)*np.kron(2*sy,2*sy)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sz, sz).tolist(), [0, N - 1])).mean)*np.kron(2*sz,2*sz)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sz, so).tolist(), [0, N - 1])).mean)*np.kron(2*sz,2*so)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, sz).tolist(), [0, N - 1])).mean)*np.kron(2*so,2*sz)#+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sx, sz).tolist(), [0, N - 1])).mean)*np.kron(2*sx,2*sz)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sz, sx).tolist(), [0, N - 1])).mean)*np.kron(2*sz,2*sx)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sy, sz).tolist(), [0, N - 1])).mean)*np.kron(2*sy,2*sz)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sz, sy).tolist(), [0, N - 1])).mean)*np.kron(2*sz,2*sy)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, sx).tolist(), [0, N - 1])).mean)*np.kron(2*so,2*sx)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sx, so).tolist(), [0, N - 1])).mean)*np.kron(2*sx,2*so)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, sy).tolist(), [0, N - 1])).mean)*np.kron(2*so,2*sy)+(vstate.expect(nk.operator.LocalOperator(hi, np.kron(sy, so).tolist(), [0, N - 1])).mean)*np.kron(2*sy,2*so)
            p2=np.reshape(p2, (4,4))
            ent2=np.complex128(-np.trace(p2*np.log(p2)))
            MI=2*ent1-ent2
            MIEX=2*ent1ex-ent2ex
            print('██████████████████ЭНТРОПИИ NQS████████████████████')
            print('h=', h)
            print('одночастичная=', ent1, 'двучастичная=', ent2, 'MI=', MI)
            print('██████████████████ЭНТРОПИИ ДИАГОНАЛИЗАЦИЯ████████████████████')
            print('h=', h)
            print('одночастичная=', ent1ex, 'двучастичная=', ent2ex, 'MI=', MIEX)
            print('██████████████████КОРРЕЛЯТОРЫ ДИАГОНАЛИЗАЦИЯ████████████████████')
            print('sz', abs(psi@(ssz@psi)))
            print('sx', abs(psi@(ssx@psi)))
            print('sy', abs(psi@(ssy@psi)))
            print('so', abs(psi@(sso@psi)))
            print('soo', abs(psi@(soo@psi)))
            print('szz', abs(psi@(szz@psi)))
            print('sxx', abs(psi@(sxx@psi)))
            print('syy', abs(psi@(syy@psi)))
            print('sxy', abs(psi@(sxy@psi)))
            print('syx', abs(psi@(syx@psi)))
            print('szo', abs(psi@(szo@psi)))
            print('soz', abs(psi@(soz@psi)))
            print('szy', abs(psi@(szy@psi)))
            print('syz', abs(psi@(syz@psi)))
            print('szx', abs(psi@(szx@psi)))
            print('sxz', abs(psi@(sxz@psi)))
            print('sox', abs(psi@(sox@psi)))
            print('sxo', abs(psi@(sxo@psi)))
            print('syo', abs(psi@(syo@psi)))
            print('soy', abs(psi@(soy@psi)))
            
            print('██████████████████КОРРЕЛЯТОРЫ NQS████████████████████')
            print('soso', vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, so).tolist(), [0, N - 1])).mean)
            print('sosz', vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, sz).tolist(), [0, N - 1])).mean)
            print('szso', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sz, so).tolist(), [0, N - 1])).mean)
            print('sxsy', vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, so).tolist(), [0, N - 1])).mean)
            print('sysx', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sy, sx).tolist(), [0, N - 1])).mean)
            print('sysz', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sy, sz).tolist(), [0, N - 1])).mean)
            print('szsy', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sz, sy).tolist(), [0, N - 1])).mean)
            print('sosy', vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, sy).tolist(), [0, N - 1])).mean)
            print('syso', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sy, so).tolist(), [0, N - 1])).mean)
            print('sosx', vstate.expect(nk.operator.LocalOperator(hi, np.kron(so, sx).tolist(), [0, N - 1])).mean)
            print('sxso', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sx, so).tolist(), [0, N - 1])).mean)
            print('szsy', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sz, sy).tolist(), [0, N - 1])).mean)
            print('sysz', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sy, sz).tolist(), [0, N - 1])).mean)
            print('sxsz', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sx, sz).tolist(), [0, N - 1])).mean)
            print('szsx', vstate.expect(nk.operator.LocalOperator(hi, np.kron(sz, sx).tolist(), [0, N - 1])).mean)
            print('sx', vstate.expect(nk.operator.LocalOperator(hi, sx.tolist(), [0])).mean)
            print('sy', vstate.expect(nk.operator.LocalOperator(hi, sy.tolist(), [0])).mean)
            
            return ent1, ent2, MI
N=10
ent1, ent2, MI= energy(10, 0.5)
ent1, ent2, MI= energy(10, 0.8)
#ent1, ent2, MI= energy(10, 1.5)