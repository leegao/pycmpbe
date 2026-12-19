/* Minimal SONAME=libxml2.so.2 shim for hosts lacking legacy libxml2.so.2.
 *
 * libLLVM-15.so.1 declares DT_NEEDED libxml2.so.2 solely for
 * llvm::windows_manifest::WindowsManifestMerger (unused by pyllvm).
 * Built automatically by CMake when libxml2.so.2 is absent on the host.
 */
#include <stdio.h>
#include <stdlib.h>

static void pyllvm_libxml2_shim_trap(const char *sym) {
  fprintf(stderr,
          "pyllvm: unexpected call to stubbed libxml2.so.2 symbol '%s'\n", sym);
  abort();
}

void (*xmlFree)(void *) = free;

#define STUB_FN(name) \
  void *name(void) { pyllvm_libxml2_shim_trap(#name); return NULL; }

STUB_FN(xmlNewNs)
STUB_FN(xmlFreeNs)
STUB_FN(xmlDocDumpFormatMemoryEnc)
STUB_FN(xmlKeepBlanksDefault)
STUB_FN(xmlDocSetRootElement)
STUB_FN(xmlNewDoc)
STUB_FN(xmlAddChild)
STUB_FN(xmlStrdup)
STUB_FN(xmlCopyNamespace)
STUB_FN(xmlNewProp)
STUB_FN(xmlFreeNode)
STUB_FN(xmlUnlinkNode)
STUB_FN(xmlDocGetRootElement)
STUB_FN(xmlReadMemory)
STUB_FN(xmlSetGenericErrorFunc)
STUB_FN(xmlFreeDoc)
