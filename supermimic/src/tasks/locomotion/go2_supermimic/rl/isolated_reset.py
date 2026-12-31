"""SC-v1.7: isolate MjLab's reset-time actuator write to the initialized rows.

Only the SC robot instance's fused position group is scoped during a partial
reset. The four normal publications and all full resets use MjLab unchanged.
"""
def reset(adapter,ids):
    raw=adapter.raw_env
    if ids.numel()==adapter.num_envs:
        return raw.reset(env_ids=ids)
    if not adapter.robot._builtin_group._delayed_groups:
        return raw.reset(env_ids=ids)
    group=adapter.robot._builtin_group
    if group._index_groups or len(group._delayed_groups)!=1:
        raise RuntimeError('Unexpected SC actuator grouping')
    row,=group._delayed_groups
    db=row.delay_buffer
    if not db.is_initialized or db.update_period<=0:
        raise RuntimeError('Partial initialization before full SC reset')
    # The group object belongs to one robot. Do not patch the library, global
    # methods, the delay buffer shared with reset(), or the PD tick function.
    def scoped_write(data):
        targets=getattr(data,row.target_attr)[:,row.target_ids]
        db.backfill(targets,ids)
        # Match the original first push for reset rows and preserve exactly
        # the old full-size randint/rand draws. No samples are committed to
        # continuing rows. Only IDs being initialized start their lag clock.
        due=(db._step_count+db._phase_offsets).remainder(db.update_period)==0
        sampled=db._sample_lags(due)
        db.set_lags(sampled[ids],ids)
        db._step_count[ids]+=1
        data.write_ctrl(db.peek()[ids],row.ctrl_ids,env_ids=ids)
        writes.append(1)
    if 'apply_controls' in vars(group):
        raise RuntimeError('Unexpected nested actuator override')
    writes=[]
    group.apply_controls=scoped_write
    try:
        value=raw.reset(env_ids=ids)
    finally:
        del group.apply_controls
    if len(writes)!=1:
        raise RuntimeError('Expected exactly one actuator write at partial reset')
    return value
