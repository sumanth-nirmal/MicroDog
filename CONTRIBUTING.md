# Helping out

Thank you for wanting to help the dog. The most useful things right now:

- **Try the simulator** and [tell me](https://github.com/sumanth-nirmal/microdog/issues) if something breaks.
- **Suggest a trick.** The best ones get trained.
- **Build one.** I am still waiting for my Micro Duck to be delivered. If you build one before me, start with
  [body/BUILD.md](body/BUILD.md) and let me know about any issues.

## Changing the simulator

    cd simulator
    npm install
    npm run dev
    npm test

Run `npm test` before you open a pull request. It drives the real policies without a browser and takes about half a minute.

## Changing the training

See [training/README.md](training/README.md). If you send a new policy, say how you tested it: how many robots, how long,
and how many fell. A short video says more than a reward curve.

## Licences

Code you send is shared under Apache 2.0. Anything shaped from Pollen Robotics' models stays under CC BY-NC-SA 4.0. See
[NOTICE.md](NOTICE.md).
