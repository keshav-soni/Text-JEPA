"""Point identities and exposure accounting for the fixed-checkpoint probe study."""
STEPS=(0,100,300,600,1000)
WEIGHTS=(10,25,50)


def point_id(weight,step):
    if step not in STEPS or weight not in WEIGHTS:
        raise ValueError('Unsupported dynamics point')
    return 'shared_init_step_000000' if step==0 else f'sigreg_{weight}_step_{step:06d}'


def exposure(step,population=18042):
    return dict(encoder_optimizer_step=step,encoder_processed_windows=step*64,
                effective_data_epochs=step*64/population,
                sampler_epochs=step/(population//64))


def expected_grid():
    return {(weight,step) for weight in WEIGHTS for step in STEPS}
