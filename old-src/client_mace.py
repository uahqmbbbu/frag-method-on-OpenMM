import sys
sys.path.append("/home/jiabao/source/frag-openmm/release/lib")
import ipc_python
import numpy as np
from ase import Atoms
from mace.calculators.mace import MACECalculator
from mace.calculators import mace_mp, mace_off

from ase.io import write
from datetime import datetime


SERVER_IP = "127.0.0.1"
LOCAL_ENDIAN = ipc_python.LocalEndianness()

config: ipc_python.ClientConfig
swap: bool
client_name: str
models: MACECalculator


def PrepareModel(model_path: str) -> MACECalculator:
    calc = mace_off(
        model=model_path,
        device="cpu",
        default_dtype="float32",
    )

    Z = [6, 1, 1, 1, 1]  # CH4
    positions = [
        [0.0, 0.0, 0.0],
        [0.63, 0.63, 0.63],
        [-0.63, -0.63, 0.63],
        [-0.63, 0.63, -0.63],
        [0.63, -0.63, -0.63],
    ]
    atoms = Atoms(numbers=Z, positions=positions)
    atoms.calc = calc
    energy = atoms.get_potential_energy()  # eV

    return calc


def ModelCalc(
    model: MACECalculator, input: ipc_python.InputMessage
) -> ipc_python.OutputMessage:
    atoms = Atoms(
        numbers=input.type, positions=np.array(input.coord).reshape(-1, 3) * 10
    )

    atoms.calc = model
    energy = atoms.get_potential_energy()
    forces = atoms.calc.results["forces"]  # 直接取缓存

    output = ipc_python.OutputMessage()
    output.n = input.n
    output.energy = float(energy)
    output.force = forces.flatten()
    #print(f"Frag force sum: {sum(output.force)}", flush=True)

    '''
    timestamp = datetime.now().strftime("%H%M%S_%f")
    filename = f"./debug/structure_{timestamp}.xyz"
    write(filename, atoms)
    '''

    return output

def main():
    PORT = int(sys.argv[1])
    connect_fd = ipc_python.ConnectServer(SERVER_IP, PORT)
    if connect_fd < 0:
        return 1

    ipc_python.SetTCPNoDelay(connect_fd, "CLIENT")

    config_success, config = ipc_python.ReceiveInitConfig(connect_fd, LOCAL_ENDIAN)
    if not config_success:
        print("CLIENT: fail to receive init config")
        return 1

    swap = config.swap
    client_name = "CLIENT " + str(config.idx)
    models = PrepareModel(config.model_path)
    ok_ = ipc_python.Sendui32(connect_fd, client_name, ipc_python.STATUS_NORMAL)
    if not ok_:
        print("CLIENT: fail to send ready signal")
        return 1

    run: bool = True
    while run:
        ok_, command = ipc_python.Receiveui32(connect_fd, client_name)
        if not ok_:
            print(f"{client_name}: receive command signal fail.")
            return 1

        if command == ipc_python.STATUS_TERMINAL:
            print(f"{client_name}: receive terminal signal")
            break

        ok__, batch_size = ipc_python.Receiveui32(connect_fd, client_name)

        inputs = [ipc_python.InputMessage() for _ in range(batch_size)]
        for i in range(batch_size):
            inputs[i] = ipc_python.ReceiveInput(connect_fd, client_name, swap)

        for i in range(batch_size):
            output = ModelCalc(models, inputs[i])
            ipc_python.SendOutput(connect_fd, client_name, output, swap)

    close = ipc_python.CloseSocket(connect_fd)
    return close


if __name__ == "__main__":
    main()
