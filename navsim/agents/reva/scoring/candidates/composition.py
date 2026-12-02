def factor(sub):
    nc, dac, ep, ttc, comfort = sub.sigmoid().unbind(-1)
    return nc * dac * (5 * ep + 5 * ttc + 2 * comfort) / 12
