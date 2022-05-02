Welcome to the GAIL-Fail wiki!

Output Meaning:
* An Example : 
<img width="1859" alt="image" src="https://user-images.githubusercontent.com/37290277/166147701-daa9c669-e9b6-4170-80ee-39a1205dba96.png">

* In the `gail/mian.py`
```python
for t in range(0, FLAGS.GAIL.total_timesteps, FLAGS.TRPO.rollout_samples*FLAGS.GAIL.g_iters):
    time_st = time.time()
    if t % FLAGS.GAIL.eval_freq == 0:
        eval_returns, eval_lengths = evaluate(policy, env_eval)
        eval_returns_discount, eval_lengths_discount = evaluate(policy, env_eval, gamma=eval_gamma)
        log_kvs(prefix='Evaluate', kvs=dict(
            iter=t, episode=dict(
                returns=np.mean(eval_returns), lengths=int(np.mean(eval_lengths))
            ), discounted_episode=dict(
                returns=np.mean(eval_returns_discount), lengths=int(np.mean(eval_lengths_discount))
            )))

    # Generator
    generator_dataset = None
    for n_update in range(FLAGS.GAIL.g_iters):
        data, ep_infos = runner.run(policy, FLAGS.TRPO.rollout_samples)
        if FLAGS.TRPO.normalization:
            normalizers.state.update(data.state)
            normalizers.action.update(data.action)
            normalizers.diff.update(data.next_state - data.state)
        if t == 0 and n_update == 0 and not FLAGS.GAIL.learn_absorbing:
            data_ = data.copy()
            data_ = data_.reshape([FLAGS.TRPO.rollout_samples//env.n_envs, env.n_envs])
            for e in range(env.n_envs):
                samples = data_[:, e]
                masks = 1 - (samples.done | samples.timeout)[..., np.newaxis]
                masks = masks[:-1]
                assert np.allclose(samples.state[1:] * masks, samples.next_state[:-1] * masks)
        t += FLAGS.TRPO.rollout_samples
        data.reward = discriminator.get_reward(data.state, data.action)
        advantages, values = runner.compute_advantage(vfn, data)
        train_info = algo.train(max_ent_coef, data, advantages, values)
        fps = int(FLAGS.TRPO.rollout_samples / (time.time() - time_st))
        train_info['reward'] = np.mean(data.reward)
        train_info['fps'] = fps

        expert_batch = expert_dataset.sample(256)
        expert_state = np.stack([t.obs for t in expert_batch])
        expert_action = np.stack([t.action for t in expert_batch])
        train_info['mse_loss'] = policy.get_mse_loss(expert_state, expert_action)
        log_kvs(prefix='TRPO', kvs=dict(
            iter=t, **train_info
        ))

        generator_dataset = data

    # Discriminator
    if FLAGS.GAIL.reward_type in {'nn', 'vb'}:
        for n_update in range(FLAGS.GAIL.d_iters):
            batch_size = FLAGS.GAIL.d_batch_size
            d_train_infos = dict()
            for generator_subset in generator_dataset.iterator(batch_size):
                expert_batch = expert_dataset.sample(batch_size)
                expert_state = np.stack([t.obs for t in expert_batch])
                expert_action = np.stack([t.action for t in expert_batch])
                expert_mask = np.stack([t.mask for t in expert_batch]).flatten() if FLAGS.GAIL.learn_absorbing else None
                train_info = discriminator.train(
                    expert_state, expert_action,
                    generator_subset.state, generator_subset.action,
                    expert_mask,
                )
                for k, v in train_info.items():
                    if k not in d_train_infos:
                        d_train_infos[k] = []
                    d_train_infos[k].append(v)
            d_train_infos = {k: np.mean(v) for k, v in d_train_infos.items()}
            if n_update == FLAGS.GAIL.d_iters - 1:
                log_kvs(prefix='Discriminator', kvs=dict(
                    iter=t, **d_train_infos
                ))
    else:
        train_info = discriminator.train(generator_dataset.state, generator_dataset.action)
        log_kvs(prefix='Discriminator', kvs=dict(
            iter=t, **train_info
        ))
```
* NN architecture
<img width="508" alt="Snipaste_2022-05-02_00-40-40" src="https://user-images.githubusercontent.com/37290277/166171089-1295badf-0532-4f60-af5a-875c7fc710fc.png">

