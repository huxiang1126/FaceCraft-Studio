/* A real Mac app around app.py: Python runs inside this process, so the Dock icon, the name and the
   camera / microphone permission all belong to the app instead of to a terminal. */
#include <CoreFoundation/CoreFoundation.h>
#include <Python.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

static void complain(const char *text) {
    CFStringRef body = CFStringCreateWithCString(NULL, text, kCFStringEncodingUTF8);
    CFOptionFlags answer;
    CFUserNotificationDisplayAlert(0, kCFUserNotificationStopAlertLevel, NULL, NULL, NULL,
                                   CFSTR("换脸工坊打不开"), body, CFSTR("好"), NULL, NULL, &answer);
    CFRelease(body);
}

int main(void) {
    char log[2048];
    const char *home = getenv("HOME");
    if (home) {
        snprintf(log, sizeof log, "%s/Library/Logs/FaceCraft Studio.log", home);
        int fd = open(log, O_WRONLY | O_CREAT | O_TRUNC, 0600);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
    }
    if (access(STUDIO_DIR "/app.py", R_OK) || access(VENV_PYTHON, X_OK)) {
        complain("找不到软件文件。如果它们在外置硬盘上，把硬盘插好再打开。\n\n" STUDIO_DIR);
        return 1;
    }
    setenv("PATH", "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin", 1);
    setenv("PYTHONUNBUFFERED", "1", 1);
    unsetenv("PYTHONHOME");
    unsetenv("PYTHONPATH");
    chdir(STUDIO_DIR);

    PyConfig config;
    PyConfig_InitPythonConfig(&config);
    PyStatus status = PyConfig_SetBytesString(&config, &config.executable, VENV_PYTHON);
    if (!PyStatus_Exception(status)) status = PyConfig_SetBytesString(&config, &config.program_name, VENV_PYTHON);
    char *argv[] = {VENV_PYTHON, STUDIO_DIR "/app.py"};
    if (!PyStatus_Exception(status)) status = PyConfig_SetBytesArgv(&config, 2, argv);
    if (!PyStatus_Exception(status)) status = Py_InitializeFromConfig(&config);
    PyConfig_Clear(&config);
    if (PyStatus_Exception(status)) {
        complain("Python 环境启动不了。");
        return 1;
    }
    int code = Py_RunMain();
    if (code) complain("软件意外退出了。日志在「资源库 → Logs → FaceCraft Studio.log」。");
    return code;
}
