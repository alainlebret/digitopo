/* SPDX-License-Identifier: CECILL-2.1 */
/* Copyright (c) 2026 Alain Lebret. Distributed under the CeCILL v2.1 licence (see LICENSE). */

/*
 * The abort hook of pink26's legacy code (legacy_guard.h), for the
 * verification package. pink26 records the message and jumps back to its
 * wrapper; here the legacy functions are called directly, so an abort
 * prints the message and ends the test process. The compared functions
 * never abort once mctopo3d_init_topo3d() has allocated its two Lifos.
 */

#include <stdio.h>
#include <stdlib.h>
#include "legacy_guard.h"

void p26_legacy_abort(const char *file, int line, const char *message)
{
    fprintf(stderr, "legacy Pink code aborted at %s:%d: %s\n", file, line, message);
    abort();
}
