# Hide static dependency symbols (e.g. libc++) on RTLD_GLOBAL.
{
  global:
    XProfEventsDb*;

  local:
    *;
};
