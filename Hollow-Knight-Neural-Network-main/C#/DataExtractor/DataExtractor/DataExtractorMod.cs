using BepInEx;
using BepInEx.Logging;
using HarmonyLib;
using HutongGames.PlayMaker;
using System;
using System.Collections;
using System.IO;
using System.IO.Pipes;
using System.Text;
using System.Threading;
using UnityEngine;


[BepInPlugin("com.victorchristofoletti.dataextractor", "Hollow Knight Data Extractor", "1.1.0")]
public class DataExtractorMod : BaseUnityPlugin
{
    // 训练目标场景：Hall of Gods 的 Hornet Protector
    public const string TargetScene = "GG_Hornet_1";

    // 重开等待时间。必须使用 WaitForSecondsRealtime，避免被 Time.timeScale=3 缩放。
    private const float RestartDelaySeconds = 0.6f;
    private const float RestartVerifySeconds = 2.0f;

    PlayerState playerState;

    private readonly object stateLock = new object();

    private bool isPlayerInScene = false;

    // Controle da nossa Thread em Background
    private Thread pipeThread;
    private bool isRunning = false;

    private bool isRestarting = false;
    private string lastScene = "";

    public static DataExtractorMod Instance;

    private AutoResetEvent frameReadyEvent = new AutoResetEvent(false);

    /// <summary>当前是否在训练目标场景（GG_Hornet_1）。</summary>
    public static bool IsTargetScene()
    {
        return GameManager.instance != null
            && GameManager.instance.sceneName == TargetScene;
    }

    private void Awake()
    {
        Instance = this;
        var harmony = new Harmony("com.victorchristofoletti.dataextractor");
        harmony.PatchAll();
    }

    void Start()
    {
        // Initialize state object once to avoid Garbage Collection
        playerState = new PlayerState();

        isRunning = true;
        pipeThread = new Thread(PipeThreadLoop);

        pipeThread.IsBackground = true; // background process
        pipeThread.Start(); // initiating thread process here
                            // 

        Time.timeScale = 3f;
    }

    private void FixedUpdate()
    {
        isPlayerInScene = (GameManager.instance != null && GameManager.instance.IsGameplayScene());

        // Safeguard: Ensure player is actually in the game
        if (HeroController.instance == null || PlayerData.instance == null || !isPlayerInScene)
            return;

        lock (stateLock)
        {
            ExtractPlayerData();
        }

        frameReadyEvent.Set();
    }

    /// <summary>
    /// 战斗结束（玩家死亡或目标 boss 死亡）后重开当前 boss 房。
    /// 场景名/入口门在等待前捕获，避免等待期间游戏自己切场景后读到诸神堂。
    /// </summary>
    public void StartDeathReload()
    {
        if (isRestarting || GameManager.instance == null)
            return;

        string currentScene = GameManager.instance.sceneName;
        string entryGate = GameManager.instance.entryGateName;

        isRestarting = true;
        StartCoroutine(WaitAndReloadRoutine(currentScene, entryGate));
    }

    private IEnumerator WaitAndReloadRoutine(string currentScene, string entryGate)
    {
        // 0.6 秒真实时间（不受 timeScale=3 缩放），给死亡/胜利流程留出结算时间
        yield return new WaitForSecondsRealtime(RestartDelaySeconds);

        if (PlayerData.instance != null)
        {
            PlayerData.instance.health = PlayerData.instance.maxHealth;
            PlayerData.instance.healthBlue = 0;
        }

        if (GameManager.instance == null)
        {
            isRestarting = false;
            yield break;
        }

        if (string.IsNullOrEmpty(currentScene))
            currentScene = GameManager.instance.sceneName;
        if (string.IsNullOrEmpty(entryGate))
            entryGate = "door1";

        Logger.LogInfo("[DataExtractor] restart " + currentScene + " via gate " + entryGate);

        GameManager.instance.BeginSceneTransition(new GameManager.SceneLoadInfo
        {
            SceneName = currentScene,
            EntryGateName = entryGate,
            EntryDelay = 0f,
            Visualization = GameManager.SceneLoadVisualizations.GodsAndGlory,
            PreventCameraFadeOut = true,
            AlwaysUnloadUnusedAssets = true
        });

        // 等待场景加载完成后再检查；同一个场景重载时 sceneName 不变，
        // 所以这里用固定真实时间 + 场景名/玩家存在性做一次软校验。
        yield return new WaitForSecondsRealtime(RestartVerifySeconds);

        if (GameManager.instance == null || GameManager.instance.sceneName != currentScene)
        {
            Logger.LogWarning(
                "[DataExtractor] restart verification failed: expected "
                + currentScene + ", now "
                + (GameManager.instance != null ? GameManager.instance.sceneName : "null"));
        }
        // 注意：同一个 boss 房重载时 sceneName 不变，不要在这里清 lastScene，
        // 否则会在战斗中途把 bossMaxHp 重置为当前血量，污染归一化特征。

        isRestarting = false;
    }

    // Thread Process...
    private void PipeThreadLoop()
    {
        while (isRunning)
        {
            try
            {
                // creating a name pipe called HK_RL_Pipe
                using (var pipeServer = new NamedPipeServerStream("HK_RL_Pipe", PipeDirection.Out))
                {
                    // waiting to be connected
                    pipeServer.WaitForConnection();

                    // creating a binary byte writer for the named pipe
                    using (var writer = new BinaryWriter(pipeServer))
                    {
                        while (isRunning && pipeServer.IsConnected) // if the process is running and // if the pipe is connected
                        {
                            if (isPlayerInScene) // if the player is in a scene
                            {
                                lock (stateLock)
                                {
                                    // writing and sending through the pipe

                                    // Position flags
                                    writer.Write(playerState.px); // player x pos
                                    writer.Write(playerState.py); // player y pos
                                    writer.Write(playerState.pvx); // player x velocity
                                    writer.Write(playerState.pvy); // player y velocity

                                    // Resources flags
                                    writer.Write(playerState.hp);
                                    writer.Write(playerState.maxHp);

                                    writer.Write(playerState.soul);
                                    writer.Write(playerState.maxSoul);
                                    //writer.Write(playerState.dead);

                                    // Facing flags
                                    writer.Write(playerState.facingRight);

                                    // Movement flags
                                    writer.Write(playerState.onGround);
                                    writer.Write(playerState.falling);
                                    writer.Write(playerState.wallJumping);
                                    writer.Write(playerState.jumping);
                                    writer.Write(playerState.doubleJumping);

                                    writer.Write(playerState.dashing);
                                    writer.Write(playerState.dashCooldown);

                                    writer.Write(playerState.shadowDashing);
                                    writer.Write(playerState.shadowDashCoolDown);

                                    // Behavior flags
                                    writer.Write(playerState.canFocus);
                                    writer.Write(playerState.focusing);
                                    writer.Write(playerState.invulnerable);

                                    // Attack flags
                                    writer.Write(playerState.isAttacking);
                                    writer.Write(playerState.attackDuration);
                                    writer.Write(playerState.attackRecoveryTime);
                                    writer.Write(playerState.attackCooldownTime);
                                    writer.Write(playerState.attackForward);
                                    writer.Write(playerState.attackUp);
                                    writer.Write(playerState.attackDown);
                                    writer.Write(playerState.canCast);
                                    writer.Write(playerState.casting);

                                    // Boss Data:

                                    // Positions flags
                                    writer.Write(playerState.bx);
                                    writer.Write(playerState.by);
                                    writer.Write(playerState.bvx);
                                    writer.Write(playerState.bvy);

                                    // Resources flags
                                    writer.Write(playerState.bossHp);
                                    writer.Write(playerState.bossMaxHp);

                                    // Current boss flag
                                    //writer.Write(playerState.bossSceneHash);

                                    // Behavior flags
                                    //writer.Write(playerState.bossIsDead);
                                    writer.Write(playerState.bossState);
                                    writer.Write(playerState.bossStateAmount);
                                    writer.Write(playerState.bossSceneHash);
                                }

                                writer.Flush();
                            }

                            //Thread.Sleep(16);
                            frameReadyEvent.WaitOne();
                        }
                    }
                }
            }
            catch (Exception)
            {
                Thread.Sleep(1000);
            }
        }
    }

    private void ExtractPlayerData()
    {
        // Position 
        playerState.px = HeroController.instance.transform.position.x;
        playerState.py = HeroController.instance.transform.position.y;
        playerState.pvx = HeroController.instance.current_velocity.x;
        playerState.pvy = HeroController.instance.current_velocity.y;

        // Resources
        playerState.hp = PlayerData.instance.health;
        playerState.maxHp = PlayerData.instance.maxHealth;
        playerState.soul = PlayerData.instance.MPCharge;
        playerState.maxSoul = PlayerData.instance.maxMP;
        //playerState.dead = HeroController.instance.cState.dead;

        // Facing flags
        playerState.facingRight = HeroController.instance.cState.facingRight;

        // Machine States
        playerState.onGround = HeroController.instance.cState.onGround;
        playerState.falling = HeroController.instance.cState.falling;
        playerState.wallJumping = HeroController.instance.cState.wallJumping;
        playerState.jumping = HeroController.instance.cState.jumping;
        playerState.doubleJumping = HeroController.instance.cState.doubleJumping;


        playerState.dashing = HeroController.instance.cState.dashing;
        playerState.dashCooldown = HeroController.instance.DASH_COOLDOWN;

        playerState.shadowDashing = HeroController.instance.cState.shadowDashing;
        playerState.shadowDashCoolDown = HeroController.instance.SHADOW_DASH_COOLDOWN;

        // Behavior flags
        playerState.canFocus = HeroController.instance.CanFocus();
        playerState.focusing = HeroController.instance.cState.focusing;
        playerState.invulnerable = HeroController.instance.cState.invulnerable;

        // Attack States
        playerState.isAttacking = HeroController.instance.cState.attacking;
        playerState.attackDuration = HeroController.instance.ATTACK_DURATION;
        playerState.attackRecoveryTime = HeroController.instance.ATTACK_RECOVERY_TIME;
        playerState.attackCooldownTime = HeroController.instance.ATTACK_COOLDOWN_TIME;

        if (!HeroController.instance.cState.upAttacking &&
            !HeroController.instance.cState.downAttacking
        )
        {
            playerState.attackForward = HeroController.instance.cState.attacking;
        }

        playerState.attackUp = HeroController.instance.cState.upAttacking;
        playerState.attackDown = HeroController.instance.cState.downAttacking;


        playerState.canCast = HeroController.instance.CanCast();
        playerState.casting = HeroController.instance.cState.casting;

        // Boss Data:
        ExtractBossData();
    }

    private void ExtractBossData()
    {
        if (GameManager.instance != null)
        {
            string scene = GameManager.instance.sceneName;
            playerState.bossSceneHash = scene.GetHashCode();

            // 换场景时清空上一场的 boss 残留，避免在诸神堂/别的 boss 房
            // 继续用上一场的 bx/by/bossHp/bossMaxHp。
            if (scene != lastScene)
            {
                lastScene = scene;
                playerState.bx = 0f;
                playerState.by = 0f;
                playerState.bvx = 0f;
                playerState.bvy = 0f;
                // 只重置 maxHp/state；bossHp 和 bossStateAmount 保留到下一帧
                // 真正读到 boss 为止，避免场景刚加载时出现一帧 0 血量/0 状态的假信号。
                playerState.bossMaxHp = 0;
                playerState.bossState = -1;
            }
        }

        if (BossSceneController.IsBossScene
            && BossSceneController.Instance != null
            && BossSceneController.Instance.bosses != null)
        {
            for (int i = 0; i < BossSceneController.Instance.bosses.Length; i++)
            {
                HealthManager boss = BossSceneController.Instance.bosses[i];

                if (boss != null)
                {
                    PlayMakerFSM[] fsms = boss.gameObject.GetComponents<PlayMakerFSM>();
                    var bossRb = boss.GetComponent<Rigidbody2D>();

                    foreach (PlayMakerFSM fsm in fsms)
                    {
                        if (fsm.FsmName == "Control")
                        {
                            string stateName = fsm.ActiveStateName;

                            int stateInt = -1;
                            for (int j = 0; j < fsm.FsmStates.Length; j++)
                            {
                                if (fsm.FsmStates[j].Name == stateName)
                                {
                                    stateInt = j;
                                    break;
                                }
                            }

                            Time.timeScale = 3f;

                            // Position flags
                            playerState.bx = boss.transform.position.x;
                            playerState.by = boss.transform.position.y;

                            playerState.bvx = bossRb ? bossRb.linearVelocityX : 0;
                            playerState.bvy = bossRb ? bossRb.linearVelocityY : 0;

                            // Resource flags
                            playerState.bossHp = boss.hp;

                            // 第一次看到该 boss 时用当前血量作为最大值；
                            // 之后只在阶段转换导致上限提高时更新，避免跨 boss 残留。
                            if (playerState.bossMaxHp <= 0)
                                playerState.bossMaxHp = boss.hp;
                            else if (playerState.bossHp > playerState.bossMaxHp)
                                playerState.bossMaxHp = playerState.bossHp;

                            //playerState.bossIsDead = boss.isDead;

                            // Behavior flags
                            playerState.bossState = stateInt;
                            playerState.bossStateAmount = fsm.FsmStates.Length;
                        }
                    }
                }
            }
        }
    }

    void OnDestroy()
    {
        // Clean up the port when the game closes or mod is disabled
        isRunning = false;
        isRestarting = false;
        frameReadyEvent.Set();
        Time.timeScale = 1f;
    }
}

[HarmonyPatch(typeof(HeroController), "Die")]
public class HeroControllerDiePatch
{
    [HarmonyPrefix]
    public static bool Prefix()
    {
        // 只在训练目标场景拦截玩家死亡；其他场景交给游戏自己处理。
        if (!DataExtractorMod.IsTargetScene())
            return true;

        if (DataExtractorMod.Instance != null)
            DataExtractorMod.Instance.StartDeathReload();

        return false;
    }
}

[HarmonyPatch(typeof(HealthManager), "Die")]
public class HealthManagerDiePatch
{
    [HarmonyPrefix]
    public static bool Prefix(HealthManager __instance)
    {
        // 只在目标场景、且死亡的是 BossSceneController 登记的 boss 时拦截；
        // 不再影响普通敌人/召唤物，也不在别的 boss 房里误重开。
        if (!DataExtractorMod.IsTargetScene())
            return true;
        if (BossSceneController.Instance == null || BossSceneController.Instance.bosses == null)
            return true;
        if (Array.IndexOf(BossSceneController.Instance.bosses, __instance) < 0)
            return true;

        if (DataExtractorMod.Instance != null)
            DataExtractorMod.Instance.StartDeathReload();

        return false;
    }
}

