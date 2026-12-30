from pathlib import Path
import inspect
from verl.trainer.main_ppo import RayPPOTrainer, main

if __name__ == '__main__':
    expected=Path(__file__).parent.resolve()/'verl/trainer/ppo/ray_trainer.py'
    if Path(inspect.getfile(RayPPOTrainer)).resolve()!=expected or 'return run(self, batch)' not in inspect.getsource(RayPPOTrainer.fit):
        raise RuntimeError('Diagnostic trainer was not loaded')
    main()
