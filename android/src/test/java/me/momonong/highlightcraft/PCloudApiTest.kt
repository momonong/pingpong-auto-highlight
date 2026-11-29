package me.momonong.highlightcraft

import java.io.IOException
import java.net.URLDecoder
import java.security.MessageDigest
import java.util.UUID
import okhttp3.Interceptor
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Protocol
import okhttp3.Response
import okhttp3.ResponseBody.Companion.toResponseBody
import okio.Buffer
import org.junit.Assert.*
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder

class PCloudApiTest {
    @get:Rule val files = TemporaryFolder()
    private val id = "29757f68-f26c-4d40-a9c9-f306f9c10042"
    private val account = PCloudAccount(PCloudRegion.EU, 5392388571, "synthetic@example.invalid", "fixture-token")

    @Test fun onlyOfficialRegionReceivesPostCredentialsAndSecondFactor() {
        val formValue = UUID.randomUUID().toString() + "+"
        val password = formValue.toCharArray()
        val code = "575411".toCharArray()
        val calls = mutableListOf<String>()
        val client = PCloudApi(Interceptor { chain ->
            val request = chain.request()
            val encoded = Buffer().also { request.body!!.writeTo(it) }.readUtf8()
            assertEquals("POST", request.method)
            assertNull(request.url.query)
            calls += request.url.host + request.url.encodedPath
            val data = when (calls.size) {
                1 -> """{"result":2321,"location":{"id":2,"api":"elsewhere.invalid"}}"""
                2 -> {
                    val field = encoded.split('&').single { it.startsWith("password=") }
                    assertEquals(formValue, URLDecoder.decode(field.substringAfter('='), "UTF-8"))
                    """{"result":2297,"token":"only-a-fixture","tfatype":2,"hasdevices":true}"""
                }
                3 -> """{"result":0}"""
                else -> """{"result":0,"auth":"fixture-token","userid":5392388571,"email":"synthetic@example.invalid"}"""
            }
            response(chain, data)
        })
        val challenge = (client.login(account.email, password) as PCloudLogin.TwoFactor).challenge
        assertEquals(PCloudTwoFactor.AUTHENTICATOR, challenge.type)
        assertTrue(challenge.hasDevices)
        assertTrue(password.all { it == '\u0000' })
        client.requestCode(challenge, PCloudCodeDelivery.DEVICE)
        assertEquals(account.userId, client.verifyCode(challenge, code).userId)
        assertTrue(code.all { it == '\u0000' })
        assertEquals(listOf("api.pcloud.com/userinfo", "eapi.pcloud.com/userinfo",
            "eapi.pcloud.com/tfa_sendcodeviasysnotification", "eapi.pcloud.com/tfa_login"), calls)
    }

    @Test fun resumesFromVerifiedProviderOffsetAndReconcilesLostSaveWithoutDuplicate() {
        val contents = "0123456789".encodeToByteArray()
        val source = files.newFile().apply { writeBytes(contents) }
        val fixture = UploadFixture(contents)
        val client = PCloudApi(fixture)
        var checkpoint: PCloudUploadCheckpoint? = null
        fun upload() = client.upload(account, source, "match.mp4", id, checkpoint,
            PCloudCancellation(), { checkpoint = it }, { _, _ -> })
        assertThrows(IOException::class.java) { upload() }
        assertEquals(200L, checkpoint!!.uploadId)
        val result = upload()
        assertEquals(8876543211, result.fileId)
        assertEquals(10L, result.size)
        assertEquals(listOf(0L, 4L), fixture.offsets)
        assertEquals(1, fixture.created)
        assertEquals(1, fixture.saved)
        assertEquals(result, upload())
        assertEquals(1, fixture.saved)
    }

    @Test fun refusesExistingPublicFolderBeforeCreatingAnUpload() {
        val content = "bytes".encodeToByteArray()
        val fixture = UploadFixture(content).apply { publicFolder = true }
        val source = files.newFile().apply { writeBytes(content) }
        val client = PCloudApi(fixture)
        assertThrows(IOException::class.java) {
            client.upload(account, source, "match.mp4", id, null, PCloudCancellation(), {}, { _, _ -> })
        }
        assertEquals(0, fixture.created)
    }

    private fun response(chain: Interceptor.Chain, json: String) =
        Response.Builder().request(chain.request()).protocol(Protocol.HTTP_1_1)
            .code(200).message("OK").body(json.toResponseBody("application/json".toMediaType())).build()

    internal inner class UploadFixture(val original: ByteArray) : Interceptor {
        var created = 0
        var saved = 0
        var publicFolder = false
        val offsets = mutableListOf<Long>()
        private var bytes = ByteArray(0)
        private var name: String? = null

        override fun intercept(chain: Interceptor.Chain): Response {
            val request = chain.request()
            assertEquals("auth=fixture-token", request.header("Cookie"))
            assertNull(request.url.queryParameter("auth"))
            val data = when (request.url.encodedPath) {
                "/userinfo" -> """{"result":0,"userid":5392388571,"email":"synthetic@example.invalid"}"""
                "/listfolder" -> """{"result":2005}"""
                "/createfolderifnotexists" -> {
                    val body = Buffer().also { request.body!!.writeTo(it) }.readUtf8()
                    if (body.contains("folderid=0")) privateFolder(22, 0, "HighlightCraft")
                    else privateFolder(33, 22, "原始影片")
                }
                "/listpublinks" -> if (publicFolder) {
                    """{"result":0,"publinks":[{"metadata":{"folderid":22}}]}"""
                } else """{"result":0,"publinks":[]}"""
                "/checksumfile" -> {
                    if (saved == 0) """{"result":2009}"""
                    else fullFile(name!!, original)
                }
                "/upload_create" -> {
                    created++
                    """{"result":0,"uploadid":200}"""
                }
                "/upload_info" -> """{"result":0,"size":${bytes.size},"sha1":"${digest(bytes)}"}"""
                "/upload_write" -> {
                    val offset = request.url.queryParameter("uploadoffset")!!.toLong()
                    assertEquals("PUT", request.method)
                    assertEquals("200", request.url.queryParameter("uploadid"))
                    assertEquals(bytes.size.toLong(), offset)
                    val chunk = Buffer().also { request.body!!.writeTo(it) }.readByteArray()
                    offsets += offset
                    if (offset == 0L) {
                        bytes += chunk.copyOf(4)
                        throw IOException("connection lost after server persisted four bytes")
                    }
                    bytes += chunk
                    """{"result":0}"""
                }
                "/upload_save" -> {
                    assertArrayEquals(original, bytes)
                    val form = request.body as okhttp3.RequestBody
                    val data = Buffer().also(form::writeTo).readUtf8()
                    name = java.net.URLDecoder.decode(data.split('&').first { it.startsWith("name=") }.substringAfter("name="), "UTF-8")
                    assertTrue(data.contains("ifhash=new"))
                    saved++
                    throw IOException("connection lost after save committed")
                }
                else -> error("Unexpected fixture request ${request.url.encodedPath}")
            }
            return response(chain, data)
        }
    }

    private fun privateFolder(id: Long, parent: Long, name: String) =
        """{"result":0,"metadata":{"ismine":true,"isshared":false,"isfolder":true,"folderid":$id,"parentfolderid":$parent,"name":"$name"}}"""

    private fun fullFile(name: String, contents: ByteArray) =
        """{"result":0,"sha1":"${digest(contents)}","metadata":{"ismine":true,"isshared":false,"isfolder":false,"parentfolderid":33,"fileid":8876543211,"name":"$name","size":${contents.size}}}"""

    private fun digest(bytes: ByteArray) = MessageDigest.getInstance("SHA-1").digest(bytes)
        .joinToString("") { "%02x".format(it) }
}
