# Security policy

## Reporting a vulnerability

Email <info@n3xtgentech.it> with `[security]` in the subject. Please do not open a public
issue for anything exploitable. Expect an acknowledgement within 5 working days.

## Two defaults you must review before deploying

This repository ships a **development** configuration. Two values are permissive
on purpose, and both are called out in `.env.example`:

| Variable | Shipped default | Consequence |
|---|---|---|
| `API_KEY` | empty | **No authentication.** Anyone who can reach the port can use the model, read the served model name, and exhaust the GPU. |
| `BIND_ADDR` | `0.0.0.0` | The port is published on every interface, i.e. reachable from the LAN. |

For anything beyond a trusted single-host LAN, set both:

```dotenv
API_KEY=79e75a8b3e2d683c8d428d6d84ffdcacb952778006a94a9c9be586deb651a15b
BIND_ADDR=127.0.0.1
```

The entrypoint prints an explicit warning on every start when `API_KEY` is
empty. That warning is not decorative — treat it as a deployment blocker.

## Threat model, briefly

- The inference server is **not** a security boundary. It executes a chat
  template and returns model output; it does not sandbox prompts.
- Tool calling is enabled (`--enable-auto-tool-choice`). The server only
  *emits* tool calls — executing them is the client's responsibility, and an
  untrusted client must not be given tools with side effects.
- Model weights are mounted read-only (`:ro`). Keep it that way.
- The ROCm variants require `seccomp:unconfined` for `/dev/kfd` ioctls,
  which widens the container's syscall surface. This is a requirement of the
  ROCm stack, not a choice of this repository.
